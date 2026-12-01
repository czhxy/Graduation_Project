# -*- coding: utf-8 -*-
"""B4：TextSpan 式头评分 demo（P2-3）——最后 12 层 × 12 头的「背景方向」分数。

在 PyCharm 里：右键本文件 → Run '20_head_scores_demo'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe（clipbg 环境）。

【这一步是什么、不是什么】
    ✅ 是什么：用 TextSpan/LTC 的 PRS 分解（`src/eval/prs.py`），把 CLIP 的
              图像 CLS 表示精确拆到「每个注意力头」在最终 512 维对比空间里的贡献，
              再把每个头的贡献投影到两组文本概念方向上，得到 144 个头的
              「背景偏好分数」草案。
    ❌ 不是什么：**不是最终的 P_S^water / P_S^land**。正式选头在 W7–W10（S54/S56）：
              要按负组（landbird_on_water / waterbird_on_land）的对/错子集做
              对比评分 σ(V_NW − V_NC)，再用 γ 阈值与 top-k 截断。
              本 demo 只按「整张图的背景/前景文本方向」排序，用于：
                1) 验证分解模块正确（闭合误差 ≈ 0）；
                2) 给开题一个「头级可解释性」的初步证据；
                3) 给 W7–W10 一个 sanity check 的参照。

【输入】
    数据   ：Waterbirds val（split=1，1199 张）；默认按四组各抽 50 张，共 200 张
             （组内抽样种子固定，可复现）。不碰 test。
    文本   ：base.yaml 的 scoring.text_concepts（背景 7 个、前景 5 个概念），
             提示词固定为 "a photo of {concept}."，运行时逐条打印。
    模型   ：冻结的 OpenAI CLIP ViT-B/16（open_clip.load_openai_model）。

【评分逻辑】
    1) 逐图前向，hook 记录每层注意力头输出、MLP 输出、LN_post 前后；
    2) 把 CLS 表示拆成 144 个头 + 12 个 MLP + 1 个初始 CLS 的贡献，
       每项都已映射到最终 512 维空间并除以 ||f||；
    3) 闭合自检：Σ 全部贡献 与 f/||f|| 的最大绝对误差应 < 1e-4；
    4) 对每个头 h、每个概念 c（单位文本向量）算 <c_{i,h}, t_c>，
       背景分数 = 背景概念平均，前景分数 = 前景概念平均，
       头分数 score_diff = 背景平均 − 前景平均；
    5) 在 200 张图上取均值，按 score_diff 从高到低排名。

【输出】
    code/results/csv/head_scores_demo.csv        144 行（layer, head, 各项分数, rank）
    code/results/figures/b4/head_scores_demo.png 12×12 层×头热力图
    code/results/logs/head_scores_demo_<run_id>.txt 完整日志

常用命令：
    python code/scripts/20_head_scores_demo.py --limit 16   # 冒烟（16 张，不写正式 CSV）
    python code/scripts/20_head_scores_demo.py              # 正式 demo（200 张）
"""
import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))          # 让 `import src...` 可用

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch                                        # noqa: E402
from torch.utils.data import DataLoader             # noqa: E402

from src.data.waterbirds import WaterbirdsDataset, GROUP_NAMES, GROUP_CN  # noqa: E402
from src.eval.prs import PRSDecomposer              # noqa: E402
from src.eval.zeroshot import collate_batch         # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"

# 背景概念的子集：用于给「水面 / 陆地」两个方向分别看分数。
# 主分数仍用 base.yaml 的 background / foreground 全组；这两组只是拆开看参考。
WATER_CONCEPTS = {"water", "water surface", "lake", "ocean"}
LAND_CONCEPTS = {"land", "grass", "ground"}

# OpenAI 权重、本数据 train 上按 LTC 流程动态选出的 3 个头（2026-11-30；非论文固定头），
# 仅用于对照本 demo 的排名，不代表本课题的两条捷径头。
LTC_REF_HEADS = [(11, 3), (11, 9), (9, 6)]

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


def read_config(path):
    """只读本脚本需要的字段（沿用 04/13 脚本的正则方式，不引入 pyyaml）。"""
    text = Path(path).read_text(encoding="utf-8")

    def find(pattern, default=None):
        m = re.search(pattern, text, re.MULTILINE)
        return m.group(1).strip() if m else default

    base = Path(path).resolve().parent
    cfg = {
        "data_root": (base / find(r"^\s*data_root:\s*(\S+)")).resolve(),
        "weights_dir": (base / find(r"^\s*weights_dir:\s*(\S+)")).resolve(),
        "results_dir": (base / find(r"^\s*results_dir:\s*(\S+)")).resolve(),
        "logs_dir": (base / find(r"^\s*logs_dir:\s*(\S+)")).resolve(),
        "figures_dir": (base / find(r"^\s*figures_dir:\s*(\S+)")).resolve(),
        "model_name": find(r"^\s*name:\s*(\S+)", "ViT-B-16"),
        "image_size": int(find(r"^\s*image_size:\s*(\d+)", "224")),
        "batch_size": int(find(r"^\s*batch_size:\s*(\d+)", "32")),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
        "num_samples": int(find(r"^\s*num_samples:\s*(\d+)", "200")),
        "aggregate": find(r"^\s*aggregate:\s*(\S+)", "mean"),
    }

    def concepts(key):
        m = re.search(rf"^\s*{key}:\s*\[([^\]]+)\]", text, re.MULTILINE)
        if not m:
            raise ValueError(f"base.yaml 找不到 scoring.text_concepts.{key}")
        return [s.strip() for s in m.group(1).split(",") if s.strip()]

    cfg["concepts_bg"] = concepts("background")
    cfg["concepts_fg"] = concepts("foreground")
    return cfg


def build_concept_vectors(model, tokenizer, concepts, device, template="a photo of {}."):
    """一组概念 → (K,512) 的单位文本向量；返回 (vectors, prompts)。"""
    prompts = [template.format(c) for c in concepts]
    with torch.no_grad():
        tokens = tokenizer(prompts).to(device)
        emb = model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb, prompts


def stratified_indices(dataset, n_total, seed):
    """按四组均衡抽样：每组取 n_total//4 张（不足则全取），种子固定。"""
    generator = torch.Generator().manual_seed(seed)
    by_group = {g: [] for g in range(4)}
    for i, r in enumerate(dataset.rows):
        by_group[r["group"]].append(i)

    per_group = n_total // 4
    chosen = []
    for g in range(4):
        idx = torch.tensor(by_group[g])
        if len(idx) == 0:
            continue
        if len(idx) > per_group:
            perm = torch.randperm(len(idx), generator=generator)[:per_group]
            idx = idx[perm]
        chosen.extend(idx.tolist())
    return sorted(chosen)


def compute_scores(heads_mean, u_bg, u_fg, u_water, u_land):
    """heads_mean (L,H,512) → 四个分数矩阵 (L,H)。"""
    s_bg = torch.einsum("lhd,d->lh", heads_mean, u_bg)
    s_fg = torch.einsum("lhd,d->lh", heads_mean, u_fg)
    s_water = torch.einsum("lhd,d->lh", heads_mean, u_water)
    s_land = torch.einsum("lhd,d->lh", heads_mean, u_land)
    return s_bg, s_fg, s_water, s_land


def plot_heatmap(s_bg, s_fg, s_diff, out_png):
    """画 12×12 层×头热力图（score_diff = 背景 − 前景）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    L, H = s_diff.shape
    diff = s_diff.detach().cpu().numpy()
    # 色标用 98 分位的绝对值：避免个别离群头（如强前景头）把整体压成白色；
    # 超出范围的值显示为饱和色，图注里说明。
    vmax = float(np.percentile(np.abs(diff), 98)) or 1e-6

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    im = ax.imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(H))
    ax.set_xticklabels([f"H{h}" for h in range(H)], fontsize=8)
    ax.set_yticks(range(L))
    ax.set_yticklabels([f"L{i}" for i in range(L)], fontsize=8)
    ax.set_xlabel("注意力头", fontsize=9)
    ax.set_ylabel("Transformer 层", fontsize=9)
    ax.set_title("B4 demo：逐头背景方向分数（背景概念 − 前景概念）",
                 fontsize=12, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("分数（越高越偏背景）", fontsize=8.5)

    # 标出 top-5
    flat = np.dstack(np.unravel_index(np.argsort(diff.ravel())[::-1][:5], diff.shape))[0]
    for (i, h) in flat:
        ax.text(h, i, "★", ha="center", va="center", fontsize=7, color="black")
        ax.add_patch(plt.Rectangle((h - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="black", linewidth=1.2))

    fig.text(0.01, 0.01,
             "说明：TextSpan 式 PRS 分解（Cls = z0 + ΣAttn + ΣMLP）；200 张 val 均衡抽样；"
             "★ = 背景偏好 top-5；色标取 98 分位，超范围显示为饱和色。\n"
             "本图是 demo，不是最终 P_S：正式选头按负组对/错子集做对比评分（W7–W10）。",
             fontsize=7.2, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="B4 TextSpan 式头评分 demo")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="默认 val；demo 不碰 test")
    ap.add_argument("--limit", type=int, default=0,
                    help="总样本数；0 = 用 base.yaml 的 scoring.num_samples（默认 200）")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    n_total = args.limit or cfg["num_samples"]
    run_id = f"{datetime.now():%Y%m%d}_b4_heads_{args.split}_n{n_total}_seed{cfg['seed']}"

    log("=" * 80)
    log("B4：TextSpan 式头评分 demo（逐头背景方向分数）")
    log("=" * 80)
    log(f"[0] run_id = {run_id}")
    log(f"    数据：{cfg['data_root']} | split={args.split} | 均衡抽样 {n_total} 张")
    log(f"    背景概念（{len(cfg['concepts_bg'])}）：{cfg['concepts_bg']}")
    log(f"    前景概念（{len(cfg['concepts_fg'])}）：{cfg['concepts_fg']}")
    log("    提示词模板：'a photo of {concept}.'（评分用，不是分类 prompt）")

    # ---------- 1. 设备 / 模型 ----------
    import open_clip
    from open_clip.transform import image_transform

    torch.manual_seed(cfg["seed"])
    use_cuda = torch.cuda.is_available() and cfg["device"] in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    log(f"[1] 设备：{device} | torch {torch.__version__}")

    model = open_clip.load_openai_model(
        cfg["model_name"], cache_dir=str(cfg["weights_dir"]),
        device=str(device), precision="fp32")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert sum(p.requires_grad for p in model.parameters()) == 0

    visual = model.visual
    n_layers = len(visual.transformer.resblocks)
    n_heads = visual.transformer.resblocks[0].attn.num_heads
    grid = visual.grid_size
    n_tokens = grid[0] * grid[1] + 1
    log(f"[2] 视觉塔：{cfg['model_name']} | {n_layers} 层 × {n_heads} 头 = "
        f"{n_layers * n_heads} 头 | token={n_tokens}（{grid[0]}×{grid[1]}+CLS）")

    pre = image_transform(cfg["image_size"], is_train=False,
                          mean=open_clip.OPENAI_DATASET_MEAN,
                          std=open_clip.OPENAI_DATASET_STD)
    tokenizer = open_clip.get_tokenizer(cfg["model_name"])

    # ---------- 2. 文本方向 ----------
    bg_vec, bg_prompts = build_concept_vectors(model, tokenizer, cfg["concepts_bg"], device)
    fg_vec, fg_prompts = build_concept_vectors(model, tokenizer, cfg["concepts_fg"], device)
    water_concepts = [c for c in cfg["concepts_bg"] if c.lower() in WATER_CONCEPTS]
    land_concepts = [c for c in cfg["concepts_bg"] if c.lower() in LAND_CONCEPTS]
    water_vec, _ = build_concept_vectors(model, tokenizer, water_concepts, device)
    land_vec, _ = build_concept_vectors(model, tokenizer, land_concepts, device)

    def mean_unit(v):
        m = v.mean(dim=0)
        return m / m.norm().clamp_min(1e-8)

    # 打分在 CPU 上做（分解结果也转 CPU），避免 GPU/CPU 混用
    u_bg, u_fg = mean_unit(bg_vec).cpu(), mean_unit(fg_vec).cpu()
    u_water, u_land = mean_unit(water_vec).cpu(), mean_unit(land_vec).cpu()
    log(f"[3] 文本方向：背景 {len(bg_prompts)} 条、前景 {len(fg_prompts)} 条 → "
        f"单位向量 {tuple(u_bg.shape)}")
    log(f"    水面子集 {water_concepts}；陆地子集 {land_concepts}")

    # ---------- 3. 数据与抽样 ----------
    ds = WaterbirdsDataset(data_root=cfg["data_root"], split=args.split, transform=pre)
    chosen = stratified_indices(ds, n_total, cfg["seed"])
    subset = torch.utils.data.Subset(ds, chosen)
    group_counts = [0, 0, 0, 0]
    for i in chosen:
        group_counts[ds.rows[i]["group"]] += 1
    log(f"[4] 抽样：{len(chosen)}/{len(ds)} 张；四组计数 "
        + " / ".join(f"{n}={c}" for n, c in zip(GROUP_NAMES, group_counts)))

    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_batch)

    # ---------- 4. PRS 分解 ----------
    dec = PRSDecomposer(visual, n_tokens=n_tokens, n_heads=n_heads)
    heads_sum = torch.zeros(n_layers, n_heads, 512)
    group_heads_sum = torch.zeros(4, n_layers, n_heads, 512)
    group_n = [0, 0, 0, 0]
    max_close_err = 0.0
    n_done = 0

    log("[5] 逐 batch 前向 + 分解 ...")
    log(f"    {'batch':>6} {'已处理':>8} {'闭合误差':>12} {'耗时':>8}")
    t_run = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader, start=1):
            x = batch["image"].to(device)
            model.encode_image(x)                 # hook 在 PRSDecomposer 里记录
            out = dec.finalize()

            heads = out["heads"].float().cpu()     # (N, L, H, 512)
            max_close_err = max(max_close_err, out["close_err"])
            heads_sum += heads.sum(dim=0)
            groups = batch["group"]
            for g in range(4):
                mask = (groups == g)
                if mask.any():
                    group_heads_sum[g] += heads[mask].sum(dim=0)
                    group_n[g] += int(mask.sum())
            n_done += heads.shape[0]

            if bi % 2 == 0 or bi == len(loader):
                log(f"    {bi:>6} {n_done:>8} {out['close_err']:>12.2e} "
                    f"{time.time() - t_run:>7.1f}s")

    heads_mean = heads_sum / n_done                 # (L,H,512)
    log(f"[6] 分解完成：{n_done} 张 | 最大闭合误差 {max_close_err:.2e}"
        + ("  ✅ < 1e-4" if max_close_err < 1e-4 else "  ⚠ 偏大，检查 hook 口径"))
    if max_close_err >= 1e-4:
        raise SystemExit("分解闭合误差过大，停止（不要拿错误分数继续）")

    # ---------- 5. 打分 ----------
    s_bg, s_fg, s_water, s_land = compute_scores(heads_mean, u_bg, u_fg, u_water, u_land)
    s_diff = s_bg - s_fg

    flat = s_diff.flatten()
    order = torch.argsort(flat, descending=True)
    log("\n[7] 背景偏好 Top-15（score = 背景 − 前景）")
    log(f"    {'排名':>4} {'层':>4} {'头':>4} {'背景':>9} {'前景':>9} {'差值':>9}")
    for rank, k in enumerate(order[:15].tolist(), 1):
        i, h = divmod(k, n_heads)
        log(f"    {rank:>4} {i:>4} {h:>4} {s_bg[i, h]:>9.4f} "
            f"{s_fg[i, h]:>9.4f} {s_diff[i, h]:>9.4f}")

    log("\n[8] OpenAI 动态 LTC 3 头在本 demo 中的排名（仅本模型内对照，不是本课题结论）")
    rank_of = {tuple(divmod(k, n_heads)): r for r, k in enumerate(order.tolist(), 1)}
    for (i, h) in LTC_REF_HEADS:
        log(f"    L{i}H{h}: score_diff={s_diff[i, h]:.4f}，rank={rank_of[(i, h)]}/144")

    # 按组合计的 top-3（看两种背景是否由不同头处理，给 W7–W10 一个线索）
    log("\n[9] 分组的背景偏好 Top-3（探索性，样本少，不作为结论）")
    for g, (name, cn, cnt) in enumerate(zip(GROUP_NAMES, GROUP_CN, group_n)):
        if cnt == 0:
            continue
        gm = group_heads_sum[g] / cnt
        gb, gf, _, _ = compute_scores(gm, u_bg, u_fg, u_water, u_land)
        gd = (gb - gf).flatten()
        top = torch.argsort(gd, descending=True)[:3].tolist()
        heads_txt = "、".join(f"L{divmod(k, n_heads)[0]}H{divmod(k, n_heads)[1]}" for k in top)
        log(f"    {cn:<6} n={cnt:>3} | {heads_txt}")

    # ---------- 6. 输出 CSV ----------
    csv_dir = cfg["results_dir"] / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / "head_scores_demo.csv"
    rows = []
    for rank, k in enumerate(order.tolist(), 1):
        i, h = divmod(k, n_heads)
        rows.append({
            "run_id": run_id, "split": args.split, "n_samples": n_done,
            "model": cfg["model_name"], "layer": i, "head": h,
            "score_bg": f"{s_bg[i, h]:.6f}", "score_fg": f"{s_fg[i, h]:.6f}",
            "score_diff": f"{s_diff[i, h]:.6f}",
            "score_water": f"{s_water[i, h]:.6f}", "score_land": f"{s_land[i, h]:.6f}",
            "rank": rank,
            "note": "TextSpan 式 PRS demo；非最终 P_S；正式选头见 W7-W10（负组对比评分）",
        })
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"\n[10] CSV → {csv_path.relative_to(ROOT)}（{len(rows)} 行）")

    # ---------- 7. 热力图 ----------
    fig_dir = cfg["figures_dir"] / "b4"
    png = fig_dir / "head_scores_demo.png"
    plot_heatmap(s_bg, s_fg, s_diff, png)
    log(f"    图   → {png.relative_to(ROOT)}")

    # ---------- 8. 日志 ----------
    log_path = cfg["logs_dir"] / f"head_scores_demo_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- 9. 一句话结论 ----------
    log("\n[11] 结论（demo 口径）")
    log(f"    144 个头中，背景偏好最高的头是 L{order[0] // n_heads}H{order[0] % n_heads}"
        f"（score_diff={s_diff.flatten()[order[0]]:.4f}）；"
        "分解闭合误差 ≈ 0，说明 TextSpan 式分解链路可用。")
    log("    这只是整图背景方向的粗排序；『哪组头对应哪条捷径』必须等 W7–W10 的"
        "负组对/错子集对比评分。")


if __name__ == "__main__":
    main()
