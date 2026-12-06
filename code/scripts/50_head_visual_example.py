# -*- coding: utf-8 -*-
"""50_head_visual_example.py —— 单个注意力头的 197×64 形态示例（L11H6）

在 PyCharm 里：右键本文件 → Run '50_head_visual_example'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe（需要 torch + open_clip + matplotlib）。

【做什么】
    取一张 Waterbirds train 的「陆鸟·水面」图（水面捷径负组，组 3），
    加载 LAION laion2b_s34b_b88k，取第 11 层第 6 头（L11H6），
    重算该头的 q/k/v 与注意力，输出每个 token 的 64 维头输出：
        o_{l,h} = A_{l,h} V_{l,h}         形状 (197, 64)
    并画出 197×64 热力图、每个 token 的模长、原图。

【为什么是 197×64】
    ViT-B/16 输入 224×224 → 14×14=196 个 patch token + 1 个 CLS = 197 个 token；
    每个头 64 维。该头对 197 个 token 各产生一个 64 维输出，所以是 197×64。
    注意这不是 197×197 的注意力权重矩阵；注意力权重是 A（197×197），
    o = A V 之后才是 197×64。

【输出】
    paper/03_图表/fig_head_L11H6_197x64.png
    code/results/csv/head_L11H6_tokens_x_channels.csv   （197 行 × 64 列 + token 列）
    code/results/logs/head_visual_L11H6.txt
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from src.data.waterbirds import WaterbirdsDataset  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import open_clip  # noqa: E402
from open_clip.transform import image_transform  # noqa: E402

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})

OUT_PNG = ROOT / "paper" / "03_图表" / "fig_head_L11H6_197x64.png"
OUT_CSV = ROOT / "code" / "results" / "csv" / "head_L11H6_tokens_x_channels.csv"
OUT_LOG = ROOT / "code" / "results" / "logs" / "head_visual_L11H6.txt"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=11)
    ap.add_argument("--head", type=int, default=6)
    ap.add_argument("--group", type=int, default=3, help="Waterbirds 组别；3=陆鸟·水面")
    ap.add_argument("--index", type=int, default=0, help="该组内第几张（0 起）")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1] 设备：{device}")

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained=args.pretrained, device=str(device), precision="fp32")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pre = image_transform(224, is_train=False,
                          mean=open_clip.OPENAI_DATASET_MEAN,
                          std=open_clip.OPENAI_DATASET_STD)
    print(f"[2] 权重：{args.pretrained}")

    ds = WaterbirdsDataset(split=args.split, transform=None)
    idxs = [i for i, r in enumerate(ds.rows) if r["group"] == args.group]
    if not idxs:
        raise SystemExit(f"组 {args.group} 在 {args.split} 中没有样本")
    idx = idxs[min(args.index, len(idxs) - 1)]
    row = ds.rows[idx]
    pil = ds[idx]["image"]
    x = pre(pil).unsqueeze(0).to(device)
    print(f"[3] 样本：group={row['group']} img_id={row['img_id']} "
          f"{row['img_filename']}（组内第 {args.index + 1}/{len(idxs)} 张）")

    blk = model.visual.transformer.resblocks[args.layer]
    captured = {}

    def pre_hook(module, inputs):
        captured["x"] = inputs[0].detach()   # LN_1 之后的输入 (N,197,768)

    handle = blk.attn.register_forward_pre_hook(pre_hook)
    try:
        with torch.no_grad():
            model.encode_image(x)
    finally:
        handle.remove()

    h_in = captured["x"]
    N, T, D = h_in.shape
    H = blk.attn.num_heads
    head_dim = D // H
    qkv = F.linear(h_in, blk.attn.in_proj_weight, blk.attn.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.reshape(N, T, H, head_dim).transpose(1, 2)
    k = k.reshape(N, T, H, head_dim).transpose(1, 2)
    v = v.reshape(N, T, H, head_dim).transpose(1, 2)

    attn = (q @ k.transpose(-1, -2)) * (head_dim ** -0.5)
    attn = attn.softmax(dim=-1)                 # (N,H,197,197)
    o = attn @ v                                # (N,H,197,64)
    o_head = o[0, args.head].float().cpu().numpy()    # (197,64)
    a_cls = attn[0, args.head, 0].float().cpu().numpy()  # CLS 对 197 个 key 的权重

    norms = np.linalg.norm(o_head, axis=1)
    print(f"[4] L{args.layer}H{args.head}: o 形状 {o_head.shape}, "
          f"mean={o_head.mean():+.5f}, std={o_head.std():.5f}, "
          f"min={o_head.min():+.5f}, max={o_head.max():+.5f}")
    print(f"    CLS 对 196 个 patch 的注意力：max={a_cls[1:].max():.4f} "
          f"@{int(a_cls[1:].argmax()) + 1}, mean={a_cls[1:].mean():.5f}")
    top_tokens = np.argsort(norms)[::-1][:5]
    print(f"    token 模长 top-5：{[(int(t), float(norms[t])) for t in top_tokens]}")

    # ---------- 保存 197×64 矩阵 ----------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["token"] + [f"ch{c}" for c in range(o_head.shape[1])])
        for t in range(o_head.shape[0]):
            tag = "CLS" if t == 0 else f"patch{t - 1}"
            w.writerow([tag] + [f"{x:.6f}" for x in o_head[t]])
    print("[5] CSV ->", OUT_CSV.relative_to(ROOT))

    # ---------- 图 ----------
    fig = plt.figure(figsize=(14.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.55, 1.15], wspace=0.28)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(pil)
    ax0.axis("off")
    ax0.set_title(f"输入图：{Path(row['img_filename']).name}\n"
                  f"组 3 陆鸟·水面（分水面捷径负组）", fontsize=9)

    ax1 = fig.add_subplot(gs[0, 1])
    vmax = float(np.percentile(np.abs(o_head), 99)) or 1e-6
    im = ax1.imshow(o_head, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax1.axhline(0.5, color="black", linewidth=0.8, linestyle="--")
    ax1.set_xlabel("64 个头维度（channel）", fontsize=9)
    ax1.set_ylabel("197 个 query token（0=CLS，1–196=patch）", fontsize=9)
    ax1.set_title(f"L11H6 的头输出 o = A·V，形状 {o_head.shape[0]}×{o_head.shape[1]}",
                  fontsize=10)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("输出值", fontsize=8)
    ax1.text(0.02, 0.985, "CLS", transform=ax1.transAxes, fontsize=7,
             va="top", ha="left",
             bbox=dict(fc="white", ec="none", alpha=0.75))
    ax1.text(0.02, 0.955, "196 patch tokens ↓", transform=ax1.transAxes,
             fontsize=7, va="top", ha="left",
             bbox=dict(fc="white", ec="none", alpha=0.75))

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(np.arange(197), norms, color="#2a78d6", linewidth=1.2)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.scatter([0], [norms[0]], color="#eb6834", zorder=5, s=22)
    ax2.annotate("CLS", (0, norms[0]), xytext=(8, 8),
                 textcoords="offset points", fontsize=8, color="#eb6834")
    ax2.set_xlabel("token 序号", fontsize=9)
    ax2.set_ylabel("该 token 的 64 维输出模长", fontsize=9)
    ax2.set_title("逐 token 输出模长", fontsize=10)
    ax2.grid(alpha=0.25)
    ax2.set_axisbelow(True)

    fig.suptitle(f"单个注意力头的具体形态：LAION ViT-B/16 · L{args.layer}H{args.head} · "
                 f"197 token × 64 维", fontsize=13)
    fig.text(0.01, 0.01,
             "说明：197×64 是「每个 token 经过该头后的 64 维输出」；"
             "注意力权重本身是 197×197，o=A·V 之后才是 197×64。"
             "PRS 取 CLS 行（197 个 key 的加权和）并映射到 512 维贡献 c。",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.close(fig)
    print("[6] PNG ->", OUT_PNG.relative_to(ROOT))

    OUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    OUT_LOG.write_text(
        f"pretrained={args.pretrained}\nlayer={args.layer} head={args.head}\n"
        f"split={args.split} group={args.group} index={args.index}\n"
        f"img_id={row['img_id']} file={row['img_filename']}\n"
        f"o_shape={o_head.shape}\nmean={o_head.mean():.8f} std={o_head.std():.8f}\n"
        f"min={o_head.min():.8f} max={o_head.max():.8f}\n"
        f"cls_attn_patch_max={a_cls[1:].max():.8f} "
        f"argmax={int(a_cls[1:].argmax()) + 1}\n",
        encoding="utf-8")
    print("[7] LOG ->", OUT_LOG.relative_to(ROOT))


if __name__ == "__main__":
    main()
