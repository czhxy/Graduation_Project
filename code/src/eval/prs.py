# -*- coding: utf-8 -*-
"""TextSpan / LTC 式 PRS 分解：把 CLIP 视觉编码器的 CLS 表示拆到每个注意力头。

原理（TextSpan 2024 / LTC 2026 的 PRS 口径）
--------------------------------------------
CLIP ViT 的图像表示（open_clip 的 VisionTransformer）：

    z0 --12 个 ResidualAttentionBlock--> z_L
    f = Proj( LN_post(z_L[CLS]) )

每个 block 做两次残差：
    z <- z + Attn(LN_1(z))       # 12 个头拼起来再过 out_proj
    z <- z + MLP(LN_2(z))

因此 CLS 行**精确**分解为：

    z_L[CLS] = z0[CLS] + Σ_i a_i[CLS] + Σ_i m_i[CLS]

其中 a_i[CLS] 是第 i 层注意力对 CLS 的更新，可再拆成 12 个头：

    a_i[CLS] = Σ_h Σ_j ( W_out[:, 64h:64h+64] @ o_{i,h,j} + b_out/12 )

o_{i,h,j} 是第 h 头对第 j 个 token 的加权 value。LN_post 对固定输入是
**逐样本仿射变换**（减均值 μ、除标准差 σ、乘 γ 加 β），所以把 μ 按
(2L+1)×197×12 个分量均摊后，每个头分量都能严格映射到最终 512 维对比空间：

    c_{i,h} = Proj( (Σ_j o'_{i,h,j} − μ/((2L+1)·197·12)) · γ/σ ) / ||f||

闭合关系（本模块会返回误差供调用方断言）：

    Σ_{i,h} c_{i,h} + Σ_i c^{mlp}_i + c^{z0} = f / ||f||

这正是 LTC 的 PRSLogger（`prs_hook.py` 的 `_normalize_attentions_spatial`）
所做的事情；区别只是 LTC 改写了模型源码并自带 hook_manager，本模块用
open_clip 标准模块的 forward hook 实现，数学口径一致。

不做的事
--------
只记录 CLS 位置；不负责选头、不负责抑制、不写文件。选头/抑制见 W7–W10。
"""
from __future__ import annotations

import torch


class PRSDecomposer:
    """给 open_clip 的 visual（CLIPVisionTransformer.visual）挂 hook，做逐头分解。

    参数
    ----
    visual   : `model.visual`（open_clip 的 VisionTransformer 实例）
    n_tokens : token 数（224 输入、patch 16 → 197）
    n_heads  : 每层头数（ViT-B/16 → 12）

    用法
    ----
        dec = PRSDecomposer(model.visual)
        with torch.no_grad():
            feat = model.encode_image(x)      # 正常前向，hook 自动记录
            out = dec.finalize()              # 返回逐头贡献与闭合误差
        dec.close()                           # 移除 hook（换模型/结束前调用）

    out 是 dict：
        heads    : (N, L, H, 512)  每层每头的贡献（最终对比空间、已除 ||f||）
        mlps     : (N, L, 512)     每层 MLP 的贡献
        z0       : (N, 512)        初始 CLS（含位置编码）的贡献
        f_unit   : (N, 512)        归一化后的图像向量，用于核对分解
        close_err: float           闭合误差 max|Σ贡献 − f_unit|
        n_tokens : int
        n_heads  : int
        n_layers : int
    """

    def __init__(self, visual, n_tokens: int = 197, n_heads: int = 12):
        self.visual = visual
        self.n_tokens = n_tokens
        self.blocks = visual.transformer.resblocks
        self.n_layers = len(self.blocks)
        self.n_heads = n_heads
        self.head_dim = visual.conv1.out_channels // n_heads   # 768/12 = 64

        self._handles = []
        self._reset()
        self._register_hooks()

    # ------------------------------------------------------------ hooks
    def _register_hooks(self):
        ln_post = self.visual.ln_post

        # 0) 第一层 block 的输入 = z0（ln_pre 之后）；只取 CLS 行
        def block_pre(idx):
            def hook(module, inputs):
                if idx == 0:
                    self._z0 = inputs[0][:, 0, :].detach()      # (N, 768)
            return hook

        # 1) 注意力的输入 = LN_1(x)，batch-first (N, L, 768)。
        #    不在 out_proj 上挂 hook：PyTorch 的 nn.MultiheadAttention 用
        #    F.multi_head_attention_forward(..., out_proj_weight, ...) 函数式调用，
        #    不走 out_proj 模块，hook 不会触发。这里保存输入，finalize 时按
        #    q/k/v 重算每个头的输出（与 LTC 的 attn_method="head" 口径一致）。
        def attn_pre(idx):
            def hook(module, inputs):
                self._attn_in[idx] = inputs[0].detach()
            return hook

        # 2) 每层 MLP 的输出，batch-first (N, L, 768)；只取 CLS 行
        def mlp_post(idx):
            def hook(module, inputs, output):
                self._mlp_out[idx] = output[:, 0, :].detach()   # (N, 768)
            return hook

        for i, blk in enumerate(self.blocks):
            self._handles.append(blk.register_forward_pre_hook(block_pre(i)))
            self._handles.append(blk.attn.register_forward_pre_hook(attn_pre(i)))
            self._handles.append(blk.mlp.register_forward_hook(mlp_post(i)))

        # 3) LN_post 的输入（z_L 的 CLS 行）与输出（LN 后的 CLS 行）
        def ln_pre(module, inputs):
            self._zL = inputs[0][:, 0, :].detach()              # (N, 768)

        def ln_post_hook(module, inputs, output):
            self._ln_out = output[:, 0, :].detach()             # (N, 768)

        self._handles.append(ln_post.register_forward_pre_hook(ln_pre))
        self._handles.append(ln_post.register_forward_hook(ln_post_hook))

    def close(self):
        """移除所有 hook（重复调用安全）。"""
        for h in self._handles:
            h.remove()
        self._handles = []

    def _reset(self):
        self._z0 = None
        self._zL = None
        self._ln_out = None
        self._attn_in = {}
        self._mlp_out = {}

    def reset(self):
        """清空上一批的记录（可在每批前调用；不调用也会被 finalize 覆盖）。"""
        self._reset()

    # ------------------------------------------------------------ 分解
    @torch.no_grad()
    def finalize(self):
        """在 encode_image 之后调用，返回逐头/逐层贡献。

        必须在一次完整前向之后调用；内部不修改模型，只读 hook 记录。
        """
        if self._zL is None or self._ln_out is None or self._z0 is None:
            raise RuntimeError("没有 hook 记录：先调用 model.encode_image(x) 再 finalize()")

        dev = self._zL.device
        ln = self.visual.ln_post
        W_out = [blk.attn.out_proj.weight.detach() for blk in self.blocks]
        b_out = [blk.attn.out_proj.bias.detach() for blk in self.blocks]
        proj = self.visual.proj.detach()                         # (768, 512)
        gamma = ln.weight.detach()                               # (768,)
        beta = ln.bias.detach()
        eps = ln.eps

        zL = self._zL                                            # (N, 768)
        n, d = zL.shape
        mu = zL.mean(dim=-1, keepdim=True)                       # (N, 1)
        var = ((zL - mu) ** 2).mean(dim=-1, keepdim=True)
        sigma = torch.sqrt(var + eps)                            # (N, 1)
        scale = gamma / sigma                                    # (N, 768)

        # f = Proj(LN_post(z_L))；其输出应与 self._ln_out @ proj 一致
        ln_out = (zL - mu) / sigma * gamma + beta
        f = ln_out @ proj                                        # (N, 512)
        f_unit = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        # 分解窗口：2L+1 个"块"分量（L 个 attn + L 个 mlp + z0）
        D = 2 * self.n_layers + 1
        share_attn = 1.0 / (D * self.n_tokens * self.n_heads)    # 每个 (token, head) 承担
        share_block = 1.0 / D                                    # 每个块分量承担

        heads = torch.zeros(n, self.n_layers, self.n_heads, proj.shape[1],
                            device=dev, dtype=zL.dtype)
        scale_attn = self.head_dim ** -0.5                       # nn.MultiheadAttention 默认
        for i in range(self.n_layers):
            # 重算第 i 层的多头输出：输入已是 LN_1(x)，与模型内部完全一致
            h_in = self._attn_in[i]                              # (N,197,768)
            in_w = self.blocks[i].attn.in_proj_weight.detach()
            in_b = self.blocks[i].attn.in_proj_bias
            in_b = in_b.detach() if in_b is not None else None
            nn_, nt, _ = h_in.shape
            qkv = torch.nn.functional.linear(h_in, in_w, in_b)   # (N,197,3*768)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(nn_, nt, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.reshape(nn_, nt, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.reshape(nn_, nt, self.n_heads, self.head_dim).transpose(1, 2)
            attn_w = (q @ k.transpose(-1, -2)) * scale_attn       # (N,H,197,197)
            attn_w = attn_w.softmax(dim=-1)                       # eval 无 dropout
            # 只取 CLS 作为 query 的那一行，并**保留 key 维度**：
            # CLS 的更新 = Σ_j attn[CLS,j]·v_j，LTC 把每个 key 的贡献单独保留，
            # 好让 LN 的均值 μ 摊到 (2L+1)·197·12 个分量上。
            attn_cls = attn_w[:, :, 0, :]                         # (N,H,197)
            o = attn_cls.unsqueeze(-1) * v                        # (N,H,197,64)
            o = o.permute(0, 2, 1, 3).contiguous()                # (N,197,H,64)

            # 每个头的 64 维输出 → out_proj 对应列块 @ + bias/12
            # out_proj.weight (768_out, 768_in)；转置后按输入维切成 H 块 (64, 768_out)
            Wi = W_out[i].t().reshape(self.n_heads, self.head_dim, d)  # (H, 64, 768)
            raw = torch.einsum("nlhd,hde->nlhe", o, Wi)          # (N,197,H,768)
            # out_proj 的 bias 对每个 CLS 输出只加一次；分摊到 (key, head) 上
            raw = raw + (b_out[i] / (self.n_tokens * self.n_heads))[None, None, None, :]
            raw = raw - (mu * share_attn)[:, None, None, :]        # 中心化份额 (N,1,1,1)
            # LN 缩放（γ/σ）后投影；β 的份额不乘 γ/σ（与 LTC 的 bias_term 口径一致）
            c = (raw * scale[:, None, None, :]
                 + (beta * share_attn)[None, None, None, :]) @ proj   # (N,197,H,512)
            heads[:, i] = c.sum(dim=1) / f.norm(dim=-1)[:, None, None]

        mlps = torch.zeros(n, self.n_layers, proj.shape[1], device=dev, dtype=zL.dtype)
        for i in range(self.n_layers):
            raw = self._mlp_out[i] - mu * share_block            # (N,768)
            mlps[:, i] = ((raw * scale + beta * share_block) @ proj) \
                / f.norm(dim=-1, keepdim=True)

        raw0 = self._z0 - mu * share_block
        z0 = ((raw0 * scale + beta * share_block) @ proj) / f.norm(dim=-1, keepdim=True)

        total = heads.sum(dim=(1, 2)) + mlps.sum(dim=1) + z0
        close_err = float((total - f_unit).abs().max().item())

        # finalize 后清空，避免下一批混入旧数据
        self._reset()

        return {
            "heads": heads,
            "mlps": mlps,
            "z0": z0,
            "f_unit": f_unit,
            "close_err": close_err,
            "n_tokens": self.n_tokens,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
        }
