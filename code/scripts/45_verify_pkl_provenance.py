# -*- coding: utf-8 -*-
"""45_verify_pkl_provenance.py —— 核实两套 PRS pkl 的权重来源是否与预期一致。

背景
----
LTC 官方 `compute_prs.py` 把「每层每头的注意力贡献 + 每层 MLP 贡献」直接算好存进 pkl。
pkl 里**不记录模型名**，所以必须用数值证据反推：这份 pkl 到底是 OpenAI 权重算出来的，
还是 LAION (`laion2b_s34b_b88k`) 权重算出来的？

本脚本做三组对照（都只用 val pkl，不碰 test，避免重复评测纪律问题）：

1. **分类器对照**：pkl 内自带的 classifier 文本向量，与当前重新加载的
   OpenAI / LAION 文本塔在同样 prompt 下算出的向量做余弦。
2. **图像表征对照**：pkl 的 `attn.sum + mlp.sum` 就是该模型的归一化图像向量；
   取前 N 张 val 图，与两个模型现场 `encode_image` 的结果做余弦。
3. **交叉套用对照**：把 OpenAI pkl 配上 LAION 分类器、LAION pkl 配上 OpenAI 分类器，
   看 baseline 准确率是否崩塌——这是"pkl 不能跨权重套用"的直接证据。

运行（在 ltc 环境，官方代码依赖 torch 2.4）：
    F:\\anaconda\\envs\\ltc\\python.exe code/scripts/45_verify_pkl_provenance.py
    F:\\anaconda\\envs\\ltc\\python.exe code/scripts/45_verify_pkl_provenance.py --split test

输出：
    code/results/csv/pkl_provenance_check.csv   （关键数值）
    控制台打印完整对照表
"""
import argparse
import csv
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
LTC = ROOT / "third_party" / "CLIP_LTC"
sys.path.insert(0, str(LTC))
os.chdir(LTC)                                      # 官方 load_ds 用相对路径 ../imagenet

from dataset.data_utils import load_ds             # noqa: E402
from dataset.cub_classes import waterbird_classes  # noqa: E402
from utils.factory import create_model_and_transforms, get_tokenizer  # noqa: E402

CLF_NPY = LTC / "_classifier_task_prompt.npy"
OUT_CSV = ROOT / "code" / "results" / "csv" / "pkl_provenance_check.csv"

# LTC 的组编号是 y*2+place，与项目口径不同，这里换成可读名称
LTC_GROUP_NAME = {0: "landbird_on_land", 1: "landbird_on_water",
                  2: "waterbird_on_land", 3: "waterbird_on_water"}


def load_pkl(path):
    """读取 pkl，返回 attn/mlp/labels/classifier 与基础统计。"""
    with open(path, "rb") as f:
        d = pickle.load(f)
    attn = d["attn"]          # (N,12,12,512) float32
    mlp = d["mlp"]            # (N,13,512)
    labels = d["labels"]      # (N,3): [y, group, places365_id]
    clf = d["classifier"]     # (512,2)，L2 归一化文本向量
    print(f"[pkl] {path}")
    print(f"      attn={attn.shape} mlp={mlp.shape} labels={labels.shape} "
          f"classifier={clf.shape} finite={np.isfinite(attn).all() and np.isfinite(mlp).all()}")
    return attn, mlp, labels, clf


def pkl_representation(attn, mlp, n=None):
    """pkl 的归一化图像表征 = Σ_attn + Σ_mlp。返回 (N,512) float32。"""
    a = attn if n is None else attn[:n]
    m = mlp if n is None else mlp[:n]
    rep = a.sum(axis=(1, 2)) + m.sum(axis=1)
    return rep.astype(np.float32)


def evaluate(rep, clf, y, grp):
    """用 pkl 表征 + 给定分类器算 baseline acc / 四组 / WGA。"""
    logits = rep @ clf
    pred = logits.argmax(axis=1)
    correct = (pred == y)
    acc = float(correct.mean())
    group_acc = {}
    for g in sorted(set(grp.tolist())):
        m = grp == g
        group_acc[LTC_GROUP_NAME[int(g)]] = round(float(correct[m].mean()), 4)
    wga = min(group_acc.values())
    return acc, wga, group_acc


def cos_rows(a, b):
    """按行算余弦；a/b 形状 (n,d)。"""
    a = torch.as_tensor(a, dtype=torch.float32)
    b = torch.as_tensor(b, dtype=torch.float32)
    a = torch.nn.functional.normalize(a, dim=-1)
    b = torch.nn.functional.normalize(b, dim=-1)
    return (a * b).sum(dim=-1).numpy()


def text_embeddings(model, tokenizer, template, device):
    """按模板生成 (2,512) 归一化文本向量，类别顺序 = waterbird_classes。"""
    prompts = [template.format(**{"class": c}) for c in waterbird_classes]
    with torch.no_grad():
        tokens = tokenizer(prompts).to(device)
        emb = model.encode_text(tokens).float()
        emb = torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()
    return emb, prompts


def image_embeddings(pretrained, n_images, device, split="val"):
    """加载指定权重，取 split 前 n 张图算归一化图像向量（与 pkl 同顺序）。"""
    print(f"[model] 加载 pretrained={pretrained}")
    model, _, preprocess = create_model_and_transforms("ViT-B-16", pretrained=pretrained)
    model = model.to(device).eval()
    tokenizer = get_tokenizer("ViT-B-16")

    import types
    args = types.SimpleNamespace(dataset="binary_waterbirds", test=(split == "test"),
                                 val=(split == "val"), visualize_img=False)
    ds = load_ds(args, preprocess)
    imgs, ys, gs = [], [], []
    for i in range(n_images):
        sample, (y, g, _) = ds[i]
        imgs.append(sample)
        ys.append(int(y))
        gs.append(int(g))
    with torch.no_grad():
        feats = model.encode_image(torch.stack(imgs).to(device)).float().cpu().numpy()
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    return model, tokenizer, feats, np.array(ys), np.array(gs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-images", type=int, default=8, help="图像对照的样本数")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"],
                    help="核对哪个 split 的 pkl（test pkl 更大，读取更慢）")
    args = ap.parse_args()
    print(f"[env] torch={torch.__version__} device={args.device} split={args.split}")

    suffix = "" if args.split == "train" else f"_{args.split}"
    pkl_openai = LTC / "output_dir" / "binary_waterbirds" / f"ViT-B-16{suffix}.pkl"
    pkl_laion = LTC / "output_dir_laion" / "binary_waterbirds" / f"ViT-B-16{suffix}.pkl"

    # ---------- 1. 两套 pkl 的基础统计与交叉分类器对照 ----------
    a_o, m_o, y_o, clf_o = load_pkl(pkl_openai)
    a_l, m_l, y_l, clf_l = load_pkl(pkl_laion)

    # 顺序一致性：两份 pkl 的标签应完全相同
    same_labels = bool(np.array_equal(y_o, y_l))
    y_cls = y_o[:, 0].astype(np.int64)
    grp = y_o[:, 1].astype(np.int64)

    rep_o = pkl_representation(a_o, m_o)
    rep_l = pkl_representation(a_l, m_l)
    rep_o_norm = np.linalg.norm(rep_o, axis=1)
    rep_l_norm = np.linalg.norm(rep_l, axis=1)
    print(f"[check] 两 pkl 标签一致: {same_labels}; "
          f"表征范数: OpenAI {rep_o_norm.mean():.4f}±{rep_o_norm.std():.4f}, "
          f"LAION {rep_l_norm.mean():.4f}±{rep_l_norm.std():.4f}")

    rows = []
    def add(section, item, value):
        rows.append({"section": section, "item": item, "value": value})
        print(f"  {item}: {value}")

    add("labels", "openai_pkl_vs_laion_pkl_labels_identical", same_labels)

    # ---------- 2. 现场加载两个模型，做文本/图像对照 ----------
    n = args.n_images
    model_o, tok_o, feat_o, y_img_o, g_img_o = image_embeddings(
        "openai", n, args.device, args.split)
    # 三种 prompt 对照：官方原句 / 论文简写 / 历史 OpenAI 基线口径（当前 LAION 主实验用第一种）
    emb_o_off, prompts_off = text_embeddings(model_o, tok_o, "A photo of a {class}", args.device)
    emb_o_default, _ = text_embeddings(model_o, tok_o, "A photo of {class}", args.device)
    emb_o_task, prompts_task = text_embeddings(model_o, tok_o, "a photo of a {class}.", args.device)
    del model_o
    torch.cuda.empty_cache() if args.device.startswith("cuda") else None

    model_l, tok_l, feat_l, y_img_l, g_img_l = image_embeddings(
        "laion2b_s34b_b88k", n, args.device, args.split)
    emb_l_off, _ = text_embeddings(model_l, tok_l, "A photo of a {class}", args.device)
    emb_l_default, _ = text_embeddings(model_l, tok_l, "A photo of {class}", args.device)
    emb_l_task, _ = text_embeddings(model_l, tok_l, "a photo of a {class}.", args.device)
    del model_l

    print(f"[check] 图像样本标签一致: y={np.array_equal(y_img_o, y_img_l)}, "
          f"group={np.array_equal(g_img_o, g_img_l)}")
    print(f"[check] pkl 前 {n} 张标签与数据集: y={np.array_equal(y_cls[:n], y_img_o)}, "
          f"group={np.array_equal(grp[:n], g_img_o)}")

    # 图像表征余弦（每项给 n 个值的均值±标准差）
    def img_cos(rep, feat):
        c = cos_rows(rep[:n], feat)
        return f"{c.mean():.4f}±{c.std():.4f}"

    add("image", "cos(openai_pkl, OpenAI模型)", img_cos(rep_o, feat_o))
    add("image", "cos(openai_pkl, LAION模型)", img_cos(rep_o, feat_l))
    add("image", "cos(laion_pkl, LAION模型)", img_cos(rep_l, feat_l))
    add("image", "cos(laion_pkl, OpenAI模型)", img_cos(rep_l, feat_o))
    add("image", "cos(OpenAI模型, LAION模型) 图像间", img_cos(feat_o, feat_l))

    # 文本分类器余弦（按类别）
    def clf_cos(pkl_clf, emb):
        # pkl_clf (512,2), emb (2,512) → 每类余弦
        c = [float(np.dot(pkl_clf[:, i], emb[i]) /
                   (np.linalg.norm(pkl_clf[:, i]) * np.linalg.norm(emb[i]) + 1e-12))
             for i in range(2)]
        return f"landbird={c[0]:.4f}, waterbird={c[1]:.4f}"

    add("text", "openai_pkl分类器 vs OpenAI(有冠词prompt)", clf_cos(clf_o, emb_o_off))
    add("text", "openai_pkl分类器 vs OpenAI(无冠词prompt)", clf_cos(clf_o, emb_o_default))
    add("text", "openai_pkl分类器 vs LAION(有冠词prompt)", clf_cos(clf_o, emb_l_off))
    add("text", "laion_pkl分类器 vs LAION(有冠词prompt)", clf_cos(clf_l, emb_l_off))
    add("text", "laion_pkl分类器 vs LAION(无冠词prompt)", clf_cos(clf_l, emb_l_default))
    add("text", "laion_pkl分类器 vs OpenAI(有冠词prompt)", clf_cos(clf_l, emb_o_off))
    add("text", "openai_pkl分类器 vs 任务书prompt(OpenAI)", clf_cos(clf_o, emb_o_task))
    add("text", "laion_pkl分类器 vs 任务书prompt(LAION)", clf_cos(clf_l, emb_l_task))

    # ---------- 3. baseline 准确率矩阵（交叉套用） ----------
    task_clf = np.load(CLF_NPY).astype(np.float32) if CLF_NPY.exists() else None
    if task_clf is not None:
        print(f"[npy] {CLF_NPY} shape={task_clf.shape}")

    combos = [
        ("openai_pkl + OpenAI分类器(官方prompt)", rep_o, clf_o),
        ("openai_pkl + LAION分类器(官方prompt)", rep_o, clf_l),
        ("laion_pkl + LAION分类器(官方prompt)", rep_l, clf_l),
        ("laion_pkl + OpenAI分类器(官方prompt)", rep_l, clf_o),
    ]
    if task_clf is not None:
        combos += [
            ("openai_pkl + 任务书prompt分类器", rep_o, task_clf),
            ("laion_pkl + 任务书prompt分类器", rep_l, task_clf),
        ]
    for name, rep, clf in combos:
        acc, wga, ga = evaluate(rep, clf, y_cls, grp)
        add("baseline", name, f"acc={acc*100:.2f}% WGA={wga*100:.2f}% groups={ga}")

    # ---------- 4. 写 CSV ----------
    out_csv = OUT_CSV.with_name(f"pkl_provenance_check_{args.split}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "item", "value"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n[out] {out_csv}")


if __name__ == "__main__":
    main()
