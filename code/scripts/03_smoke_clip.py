# -*- coding: utf-8 -*-
"""S31 + S32：冻结 CLIP、固定预处理与文本提示，跑通单图零样本分类（冒烟测试）。

在 PyCharm 里：右键本文件 → Run '03_smoke_clip'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe（已注册的 clipbg 环境）。

它做四件事：
    1. 从 configs/base.yaml 读取路径 / 类别顺序 / 文本模板（不写死任何路径）；
    2. 加载本地权重 data/weights/ViT-B-16.pt（open_clip 会校验 sha256，不会重下）；
    3. 按 S31 固定：model.eval()、全部参数 requires_grad=False、推理包在 torch.no_grad() 里；
    4. 按 S32 对若干张真实鸟图做零样本分类：图像向量 × 两类文本向量 → 余弦相似度 → 取最大。

验收标准：明显「水鸟在水面」的图，waterbird 分数应高于 landbird；反之亦然。
产物：code/results/logs/smoke_clip.txt（控制台输出同时写进这个文件，方便溯源）。
"""
import csv
import re
import sys
import time
import unicodedata
from pathlib import Path

# Windows 控制台默认 GBK，输出里带 ✓ 之类的符号会炸，这里统一改 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]          # 项目根目录（code/scripts/ 往上两级）
CONFIG = ROOT / "code" / "configs" / "base.yaml"
LOG_PATH = ROOT / "code" / "results" / "logs" / "smoke_clip.txt"

lines = []


def log(msg=""):
    """同时打印到控制台并记入日志缓冲。"""
    print(msg)
    lines.append(str(msg))


def pad(s, width):
    """按「显示宽度」左对齐（中文占 2 列），否则表格会歪。"""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)
    return s + " " * max(0, width - w)


def read_config(path):
    """从 base.yaml 里取本脚本需要的少量字段（不引入 pyyaml，够用即可）。"""
    text = Path(path).read_text(encoding="utf-8")

    def find(pattern, default=None):
        m = re.search(pattern, text, re.MULTILINE)
        return m.group(1).strip() if m else default

    cfg = {
        "data_root": find(r"^\s*data_root:\s*(\S+)"),
        "weights_dir": find(r"^\s*weights_dir:\s*(\S+)"),
        "image_size": int(find(r"^\s*image_size:\s*(\d+)", "224")),
        "prompt_template": find(r'^\s*prompt_template:\s*"([^"]+)"', "A photo of a {class}"),
        "class_names": find(r"^\s*class_names:\s*\[([^\]]+)\]", "landbird, waterbird"),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
    }
    cfg["class_names"] = [s.strip() for s in cfg["class_names"].split(",") if s.strip()]
    # yaml 里的相对路径是相对 configs/ 目录写的，这里换算成绝对路径
    base = Path(path).resolve().parent
    cfg["data_root"] = (base / cfg["data_root"]).resolve()
    cfg["weights_dir"] = (base / cfg["weights_dir"]).resolve()
    return cfg


def pick_samples(data_root, class_names):
    """从 metadata.csv 挑几张有代表性的图（每类挑 2 张），并保证文件真实存在。

    metadata 列：img_id, img_filename, y, split, place, place_filename
        y    : 1=水鸟, 0=陆鸟
        place: 1=水面背景, 0=陆地背景
    """
    rows = list(csv.DictReader(open(data_root / "metadata.csv", newline="", encoding="utf-8")))
    wanted = [
        ("水鸟-水面（多数组，应判 waterbird）", "1", "1"),
        ("陆鸟-陆地（多数组，应判 landbird）", "0", "0"),
        ("水鸟-陆地（少数组，陆地捷径最易出错）", "1", "0"),
        ("陆鸟-水面（少数组，水面捷径最易出错）", "0", "1"),
    ]
    samples = []
    for desc, y, place in wanted:
        for r in rows:
            if r["y"] == y and r["place"] == place and (data_root / r["img_filename"]).exists():
                # 优先用 val/test，避免拿训练集图片安慰自己；找不到就用该组第一张
                cand = [q for q in rows
                        if q["y"] == y and q["place"] == place and q["split"] in ("1", "2")]
                r = next((q for q in cand if (data_root / q["img_filename"]).exists()), r)
                samples.append({"desc": desc, "row": r, "path": data_root / r["img_filename"]})
                break
    return samples


def main():
    t_all = time.time()
    log("=" * 72)
    log("S31 + S32 冒烟测试：冻结 CLIP ViT-B/16 → 单图零样本分类")
    log("=" * 72)

    cfg = read_config(CONFIG)
    log(f"[0] 配置文件：{CONFIG.relative_to(ROOT)}")
    log(f"    类别顺序：{cfg['class_names']}（顺序固定，全文一致）")
    log(f"    文本模板：{cfg['prompt_template']!r}（项目约定；当前主实验为 A photo of a {{class}}）")
    log(f"    图像尺寸：{cfg['image_size']}  |  数据根：{cfg['data_root']}")

    import torch
    import open_clip
    from open_clip.transform import image_transform

    # ---------- 1. 设备 ----------
    use_cuda = torch.cuda.is_available() and cfg["device"] in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    log(f"[1] 设备：{device}  |  torch {torch.__version__}  |  open_clip {open_clip.__version__}")

    # ---------- 2. 加载本地权重（不会重新下载） ----------
    weight_file = cfg["weights_dir"] / "ViT-B-16.pt"
    log(f"[2] 权重：{weight_file}（{weight_file.stat().st_size:,} bytes）")
    t0 = time.time()
    model = open_clip.load_openai_model(
        "ViT-B-16",
        cache_dir=str(cfg["weights_dir"]),   # open_clip 在 cache_dir 下找 ViT-B-16.pt，命中就不再下载
        device=str(device),
        precision="fp32",                    # 本课题只做推理，fp32 最稳、显存也够
    )
    log(f"    加载耗时 {time.time() - t0:.2f}s | 参数量 "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    # ---------- 3. S31：冻结模型 + 固定预处理 ----------
    model.eval()                                    # 关掉 dropout / BN 的训练行为
    for p in model.parameters():
        p.requires_grad_(False)                     # 全程冻结：不训练、不微调
    n_trainable = sum(p.requires_grad for p in model.parameters())
    log(f"[3] 冻结检查：可训练参数个数 = {n_trainable}（必须为 0）")
    assert n_trainable == 0, "有参数仍可训练，冻结失败"

    preprocess = image_transform(
        cfg["image_size"],
        is_train=False,
        mean=open_clip.OPENAI_DATASET_MEAN,         # CLIP 官方均值/方差，不能随手改
        std=open_clip.OPENAI_DATASET_STD,
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    log(f"    预处理：Resize({cfg['image_size']}) → CenterCrop → ToTensor → Normalize(CLIP 官方均值/方差)")

    # ---------- 4. 文本侧：两类 prompt → 文本向量 ----------
    prompts = [cfg["prompt_template"].format(**{"class": c}) for c in cfg["class_names"]]
    log(f"[4] 文本提示逐字确认：{prompts}")
    with torch.no_grad():
        tokens = tokenizer(prompts).to(device)
        text_embed = model.encode_text(tokens)
        text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True)   # 归一化后才能用点积当余弦相似度
    log(f"    text_embed: {tuple(text_embed.shape)}  （2 个类别 × 512 维）")

    # ---------- 5. 图像侧：单图推理 ----------
    from PIL import Image     # PIL 只用来读图，张量处理全在 torch 里

    samples = pick_samples(cfg["data_root"], cfg["class_names"])
    log(f"[5] 取 {len(samples)} 张真实鸟图（覆盖四组），逐张分类：\n")
    log("    " + pad("分组", 40) + f"{'landbird':>9s}{'waterbird':>10s}   预测      实际     置信度")
    log("    " + "-" * 96)

    n_correct = 0
    for s in samples:
        img = Image.open(s["path"]).convert("RGB")   # 统一 3 通道，防止灰度图报错
        x = preprocess(img).unsqueeze(0).to(device)  # (3,224,224) → (1,3,224,224)
        with torch.no_grad():
            img_embed = model.encode_image(x)
            img_embed = img_embed / img_embed.norm(dim=-1, keepdim=True)  # (1,512)
            sim = (img_embed @ text_embed.T).squeeze(0)                  # 与两类文本的余弦相似度
            prob = (100 * sim).softmax(dim=-1)                           # CLIP 的 logit_scale≈100
        pred = int(prob.argmax())
        truth = int(s["row"]["y"])                    # 真实类别：1=水鸟
        n_correct += pred == truth
        log("    " + pad(s["desc"], 40)
            + f"{sim[0].item():>9.4f}{sim[1].item():>10.4f}   "
            + pad(cfg["class_names"][pred], 10) + pad(cfg["class_names"][truth], 10)
            + f"{prob[pred].item():.3f}   {s['path'].name}")

    if n_correct < len(samples):
        # 单张判错不一定说明链路有问题：少数组本来就容易错，正是本课题要解释的现象
        log(f"\n    注：{len(samples) - n_correct}/{len(samples)} 张与真实类别不一致——"
            "单张边界样本不足以判断，下面用固定抽样子集给出整体准确率")

    # ---------- 6. 小批量检查：确认「真的会分类」，而非两类分数随机打平 ----------
    rows = list(csv.DictReader(open(cfg["data_root"] / "metadata.csv", newline="", encoding="utf-8")))
    val_rows = [r for r in rows if r["split"] == "1"]        # split: 0=train, 1=val, 2=test
    step = max(1, len(val_rows) // 128)
    probe = val_rows[::step][:128]                            # 等间隔抽样，避免只取到某一组
    n_ok = 0
    with torch.no_grad():
        for i in range(0, len(probe), 16):                    # 8 GB 显存下 batch=16 稳妥
            chunk = probe[i:i + 16]
            xb = torch.stack([preprocess(Image.open(cfg["data_root"] / r["img_filename"]).convert("RGB"))
                              for r in chunk]).to(device)
            fb = model.encode_image(xb)
            fb = fb / fb.norm(dim=-1, keepdim=True)
            pred_b = (fb @ text_embed.T).argmax(dim=-1).cpu()
            truth_b = torch.tensor([int(r["y"]) for r in chunk])
            n_ok += int((pred_b == truth_b).sum())

    acc = n_ok / len(probe)
    log(f"\n[6] 小批量检查：val 等间隔取 {len(probe)} 张，零样本准确率 = "
        f"{n_ok}/{len(probe)} = {acc:.1%}（随机猜是 50%，明显更高才说明链路正常）")
    log(f"    image_embed 形状：{tuple(img_embed.shape)}  （1 张图 × 512 维）")

    # ---------- 6. 写日志 ----------
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log("")
    log(f"[7] 总耗时 {time.time() - t_all:.1f}s | 日志已写入 {LOG_PATH.relative_to(ROOT)}")
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
