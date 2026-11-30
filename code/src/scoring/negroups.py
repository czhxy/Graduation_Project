# -*- coding: utf-8 -*-
"""两条捷径的负组头评分（W7–W9）：按对/错子集比较每个头对 spurious 类别的贡献。

口径来源
--------
- 任务书 / 执行手册 W8–W9：取负组（landbird_on_water / waterbird_on_land），
  按模型判对（NC）与判错（NW）分子集，计算 spurious 对比分数
  σ = V_NW − V_NC，再按 γ 与 top-k 选头。
- LTC（ICML 2026）官方实现 `utils/eval_utils.py::get_counts/get_impt_heads`：
  对每个样本，把所有 144 头按「支持预测类的 logit 差」排序，取第一名头；
  统计每个头在 wrong / correct 子集中的占比 c/w；spurious 分数 = w − c，
  阈值 γ = 1 / (计数非零的头数)。

本模块同时算两种分数：
    score_cont : mean(diff | NW) − mean(diff | NC)     ← 连续版，主分数
    score_ltc  : rank-first 占比 (w − c)               ← LTC 官方口径，复现对照
其中 diff = head_logit[pred] − head_logit[other]，
    other = 真实类（判错样本）；= 第二高类（判对样本），与 LTC 的 get_other_label 一致。

输入：PRS 分解（`src/eval/prs.py`）得到的逐头 512 维贡献，已除 ‖f‖，
      因此 head_logit = heads @ text_embed.T 与 LTC 的 attns @ classifier 一致。
输出：两个方向的 (L,H) 分数矩阵与统计量，由 scripts/22_shortcut_heads.py 落 CSV。
"""
from __future__ import annotations

import torch

from src.eval.prs import PRSDecomposer

# 方向 → (负组编号, spurious 类别)。四组编号见 src/data/waterbirds.py:
#   1 = waterbird_on_land（陆地捷径负组，spurious=landbird=0）
#   3 = landbird_on_water（水面捷径负组，spurious=waterbird=1）
DIRECTIONS = {
    "water": {"group": 3, "spurious_class": 1},   # 水面捷径：陆鸟在水面 → 误判水鸟
    "land": {"group": 1, "spurious_class": 0},    # 陆地捷径：水鸟在陆地 → 误判陆鸟
}


class DirectionAccumulator:
    """单个方向的累加器：wrong / correct 子集的 diff 均值与 rank-first 计数。"""

    def __init__(self, n_layers, n_heads, name, group, spurious_class):
        self.name = name
        self.group = group
        self.spurious_class = spurious_class
        self.n_layers, self.n_heads = n_layers, n_heads
        self.sum_wrong = torch.zeros(n_layers, n_heads, dtype=torch.float64)
        self.sum_correct = torch.zeros(n_layers, n_heads, dtype=torch.float64)
        self.n_wrong = 0
        self.n_correct = 0
        self.rank_wrong = torch.zeros(n_layers, n_heads, dtype=torch.float64)
        self.rank_correct = torch.zeros(n_layers, n_heads, dtype=torch.float64)

    def add(self, diff, wrong_mask, correct_mask):
        """diff: (N,L,H)；wrong_mask / correct_mask: (N,) bool。"""
        if wrong_mask.any():
            d = diff[wrong_mask].double()
            self.sum_wrong += d.sum(dim=0)
            self.n_wrong += int(wrong_mask.sum())
            top = d.reshape(d.shape[0], -1).argmax(dim=1)     # 每个样本第一名头
            self.rank_wrong += torch.bincount(
                top, minlength=self.n_layers * self.n_heads).reshape(
                self.n_layers, self.n_heads).double()
        if correct_mask.any():
            d = diff[correct_mask].double()
            self.sum_correct += d.sum(dim=0)
            self.n_correct += int(correct_mask.sum())
            top = d.reshape(d.shape[0], -1).argmax(dim=1)
            self.rank_correct += torch.bincount(
                top, minlength=self.n_layers * self.n_heads).reshape(
                self.n_layers, self.n_heads).double()

    def result(self):
        """返回 dict：两种分数、均值 diff、γ、选中掩码。"""
        if self.n_wrong == 0 or self.n_correct == 0:
            raise RuntimeError(f"方向 {self.name} 的 wrong/correct 子集为空，无法评分")
        mean_w = (self.sum_wrong / self.n_wrong).float()
        mean_c = (self.sum_correct / self.n_correct).float()
        score_cont = mean_w - mean_c

        w_share = (self.rank_wrong / self.n_wrong).float()     # wrong 子集中排名第一的占比
        c_share = (self.rank_correct / self.n_correct).float() # correct 子集中的占比
        score_ltc = w_share - c_share                          # LTC 的 w − c
        num_nonzero = int(((w_share > 0) | (c_share > 0)).sum())
        gamma = 1.0 / num_nonzero if num_nonzero else 1.0
        selected = score_ltc > gamma

        return {
            "name": self.name, "group": self.group,
            "spurious_class": self.spurious_class,
            "n_wrong": self.n_wrong, "n_correct": self.n_correct,
            "mean_diff_wrong": mean_w, "mean_diff_correct": mean_c,
            "score_cont": score_cont, "score_ltc": score_ltc,
            "count_wrong": w_share, "count_correct": c_share,
            "gamma": gamma, "selected": selected,
            "n_selected": int(selected.sum()),
        }


@torch.no_grad()
def accumulate_scores(model, dataset, text_embed, device="cuda",
                      batch_size=16, log_every=0, directions=None):
    """在 dataset 上逐 batch 前向 + PRS 分解，累积两个方向的评分。

    返回 {方向名: DirectionAccumulator.result()}。
    """
    from torch.utils.data import DataLoader

    from src.eval.zeroshot import collate_batch

    directions = directions or DIRECTIONS
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_batch)
    visual = model.visual
    n_layers = len(visual.transformer.resblocks)
    n_heads = visual.transformer.resblocks[0].attn.num_heads
    n_tokens = visual.grid_size[0] * visual.grid_size[1] + 1
    acc = {name: DirectionAccumulator(n_layers, n_heads, name,
                                      cfg["group"], cfg["spurious_class"])
           for name, cfg in directions.items()}

    text_cpu = text_embed.detach().float().cpu()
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
            f_unit = out["f_unit"].float().cpu()        # (N,512)
            logits = f_unit @ text_cpu.t()              # (N,2)
            pred = logits.argmax(dim=-1)
            labels = batch["label"]
            groups = batch["group"]

            # other label：判对 → 第二高类；判错 → 真实类（LTC 口径）
            second = logits.topk(2, dim=1).indices[:, 1]
            correct_all = pred == labels
            other = torch.where(correct_all, second, labels)

            head_logits = heads @ text_cpu.t()          # (N,L,H,2)
            idx = torch.arange(heads.shape[0])
            diff = (head_logits[idx, :, :, pred]
                    - head_logits[idx, :, :, other])    # (N,L,H)

            for name, a in acc.items():
                in_group = groups == a.group
                a.add(diff, in_group & ~correct_all, in_group & correct_all)
            n_done += heads.shape[0]
            if log_every and bi % log_every == 0:
                print(f"    评分 batch {bi} | 已处理 {n_done} 张 | 闭合误差 {max_err:.1e}")
    finally:
        dec.close()

    return {name: a.result() for name, a in acc.items()}, {"n_done": n_done, "max_close_err": max_err}
