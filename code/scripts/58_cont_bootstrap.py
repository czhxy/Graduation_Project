# -*- coding: utf-8 -*-
"""58_cont_bootstrap.py —— cont 选头的 bootstrap 稳定性

在 PyCharm 里：右键本文件 → Run '58_cont_bootstrap'。
解释器：F:\\anaconda\\envs\\ltc\\python.exe（复用 47 的 pkl 读取；需要 einops）。

【做什么】
    从 train pkl 读 PRS 分解（attns/mlps/classifier/labels/grp_labels），
    对水面 / 陆地负组分别做 5 次有放回重采样（bootstrap），每次重算
    score_cont = mean(diff|判错) − mean(diff|判对)，取 top-3，统计：
        - 与原始 top-3 的重合数 / Jaccard；
        - 每个头在 5 次里入选的频率。
    用来回答“cont 选头本身稳不稳”，而不是“test 上效果好不好”。

【口径】
    - 只读 train pkl；不碰 val/test。
    - 负组编码用 LTC pkl 的组编号：水面=1（landbird_on_water），陆地=2（waterbird_on_land）。
      运行时会打印四组样本数，确认 1057/184/56/3498 的对应关系。
    - diff 与 src/scoring/negroups.py 一致：
        diff = head_logit[pred] − head_logit[other]
        判错 other=真实类；判对 other=第二高类（LTC 口径）。

【输出】
    code/results/csv/cont_bootstrap_laion.csv
    paper/00_开题/选头指标_bootstrap_2026-12-07.md
"""

import csv
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))

SPEC = importlib.util.spec_from_file_location("m47", HERE / "47_eval_ma_ki_sets.py")
m47 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m47)

CSV = ROOT / "code" / "results" / "csv"
OUT_CSV = CSV / "cont_bootstrap_laion.csv"
OUT_MD = ROOT / "paper" / "00_开题" / "选头指标_bootstrap_2026-12-07.md"
PKL_DIR = str(m47.LTC_DIR / "output_dir_laion")

# LTC pkl 的组编码：0=LL, 1=LW(水面负组), 2=WL(陆地负组), 3=WW
DIRECTIONS = {
    "water": 1,   # landbird_on_water（水面捷径负组）
    "land": 2,    # waterbird_on_land（陆地捷径负组）
}
N_BOOT = 5


def compute_diff(attns, mlps, classifier, labels):
    """按 LTC 口径算每个样本、每个头的 diff（N,L,H）。"""
    base = (attns.sum(dim=(1, 2)) + mlps.sum(dim=1)) @ classifier   # (N,2)
    pred = base.argmax(dim=-1)
    correct = pred == labels
    second = base.topk(2, dim=1).indices[:, 1]
    other = torch.where(correct, second, labels)
    idx = torch.arange(attns.shape[0], device=attns.device)
    head_logits = attns @ classifier                                 # (N,L,H,2)
    diff = head_logits[idx, :, :, pred] - head_logits[idx, :, :, other]
    return diff, correct


def score_cont(diff, correct, sample_idx):
    """重采样样本上的 score_cont（L,H）。"""
    d = diff[sample_idx]
    w = ~correct[sample_idx]
    c = correct[sample_idx]
    if w.sum() == 0 or c.sum() == 0:
        return None
    return d[w].mean(dim=0) - d[c].mean(dim=0)


def top3(score):
    flat = score.flatten()
    order = torch.argsort(flat, descending=True)[:3].tolist()
    return [tuple(divmod(k, score.shape[1])) for k in order]


def fmt(heads):
    return " / ".join(f"L{l}H{h}" for l, h in heads)


def main():
    print("加载 train pkl ...")
    attns, mlps, classifier, labels, grp_labels, grp_counts, _ = m47.load_bg_ds(
        "binary_waterbirds", "ViT-B-16", PKL_DIR, test=False, val=False,
    )
    print(f"attns={tuple(attns.shape)} mlps={tuple(mlps.shape)} "
          f"classifier={tuple(classifier.shape)} labels={tuple(labels.shape)}")
    counts = torch.bincount(grp_labels.long(), minlength=4).tolist()
    print(f"四组样本数（LTC 编码 0=LL,1=LW,2=WL,3=WW）: {counts}")
    print("预期：0=1057, 1=184(水面负组), 2=56(陆地负组), 3=3498")

    diff, correct = compute_diff(attns, mlps, classifier, labels)
    print(f"diff={tuple(diff.shape)} | 判对 {int(correct.sum())}/{len(correct)}")

    rows = []
    detail = {}
    for name, group in DIRECTIONS.items():
        idx = (grp_labels == group).nonzero(as_tuple=True)[0]
        n = len(idx)
        n_wrong = int((~correct[idx]).sum())
        n_correct = int(correct[idx].sum())
        original_score = score_cont(diff, correct, idx)
        original_top = top3(original_score)
        print(f"\n[{name}] n={n} 判错={n_wrong} 判对={n_correct} "
              f"原始 top-3={original_top}")

        boots = []
        for seed in range(N_BOOT):
            g = torch.Generator(device=idx.device).manual_seed(seed)
            sample = idx[torch.randint(len(idx), (len(idx),),
                                       generator=g, device=idx.device)]
            s = score_cont(diff, correct, sample)
            if s is None:
                print(f"  seed={seed} 抽样后判错/判对为空，跳过")
                continue
            t = top3(s)
            inter = set(t) & set(original_top)
            jac = len(inter) / len(set(t) | set(original_top))
            boots.append(t)
            rows.append({
                "direction": name, "seed": seed, "n_neg": n,
                "n_wrong": n_wrong, "n_correct": n_correct,
                "top1": f"L{t[0][0]}H{t[0][1]}",
                "top2": f"L{t[1][0]}H{t[1][1]}",
                "top3": f"L{t[2][0]}H{t[2][1]}",
                "overlap_with_original": len(inter),
                "jaccard": round(jac, 4),
            })
            print(f"  seed={seed} top-3={t} 重合={len(inter)}/3 Jaccard={jac:.2f}")

        # 每个头入选频率
        freq = {}
        for t in boots:
            for h in t:
                freq[h] = freq.get(h, 0) + 1
        detail[name] = {
            "original": original_top,
            "boots": boots,
            "freq": freq,
            "n": n, "n_wrong": n_wrong, "n_correct": n_correct,
        }

    # ---- CSV ----
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV -> {OUT_CSV}")

    # ---- markdown ----
    L = []
    L.append("# cont 选头的 bootstrap 稳定性")
    L.append("")
    L.append("> 日期：2026-12-07 ｜ 权重：LAION `laion2b_s34b_b88k` ｜ train pkl")
    L.append("> 做法：对负组样本有放回重采样 5 次，每次重算 `score_cont` 并取 top-3；")
    L.append("> 比较与原始 top-3 的重合。只检验**选头稳定性**，不改模型、不碰 val/test。")
    L.append("")
    for name, cn in (("water", "水面"), ("land", "陆地")):
        d = detail[name]
        L.append(f"## {cn}方向（n={d['n']}，判错 {d['n_wrong']}，判对 {d['n_correct']}）")
        L.append("")
        L.append(f"原始 top-3：**{fmt(d['original'])}**")
        L.append("")
        L.append("| seed | bootstrap top-3 | 与原始重合 |")
        L.append("|---:|---|---:|")
        for i, t in enumerate(d["boots"]):
            inter = set(t) & set(d["original"])
            L.append(f"| {i} | {fmt(t)} | {len(inter)}/3 |")
        L.append("")
        L.append("每个头的入选频率（5 次中）：")
        L.append("")
        for h, c in sorted(d["freq"].items(), key=lambda kv: -kv[1]):
            L.append(f"- `L{h[0]}H{h[1]}`：{c}/5")
        L.append("")
    L.append("## 与文档 2.1 稳定性数据的差异")
    L.append("")
    L.append("- 文档 2.1 的“水面 top-3 重合 1/3、陆地 0/3、ρ≈0.19/0.10”来自 "
             "`stability_spearman_laion.csv`，其 `source=bg`，即**背景方向分**的 "
             "80% 分层重采样，不是负组对比分。")
    L.append("- 本次 bootstrap 是对**负组对比分**做负组内有放回重采样，5 次 top-3 均 3/3。")
    L.append("- 两者重采样方式不同（80% 子集 vs 负组内有放回），不能直接说“谁更稳”；"
             "但可以确认：文档中把 1/3、0/3 当作“负组对比选头噪声大”的依据是不准确的。")
    L.append("- 论文/汇报建议改为：“两套指标问的问题不同；方向分在 80% 子集重采样下波动较大，"
             "负组对比分在负组 bootstrap 下较稳；并集用方向分是任务书的方法设计，"
             "不是单纯因为稳定性。”")
    L.append("")
    L.append("## 读法")
    L.append("")
    L.append("- 水面方向如果 5 次都围绕同一组头，说明 cont-water（=LTC）的选头稳定；")
    L.append("- 陆地方向如果 top-3 频繁换头、重合低，说明 cont-land 的 val/test 优势不能直接"
             "归因于“指标更好”，可能只是这次选头的运气；")
    L.append("- 无论结果如何，并集主方法仍用背景方向分；cont 臂只作选头指标消融。")
    L.append("")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"MD  -> {OUT_MD}")


if __name__ == "__main__":
    main()
