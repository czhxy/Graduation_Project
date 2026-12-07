# LTC 官方代码部署说明（第三方）

> **用途**：记录 LTC 官方代码的来源、版本、许可证、目录结构与运行步骤，方便换机/换 AI 复现。
> **本地代码**：`third_party/CLIP_LTC/`（已被 `.gitignore` 忽略，不纳入本项目仓库；按本说明 + commit 复现）。
> **完整版**：`third_party/CLIP_LTC/本地部署说明.md`（随代码放在本地，内容更细）。

---

## 1. 来源

| 项 | 内容 |
|---|---|
| 论文 | Yeo W J, Mao R, Abdar M, Cambria E, Satapathy R. **Locate then Correct: Debiasing Attention Heads in CLIP**. ICML 2026, PMLR 306: 148640–148677. |
| arXiv（早期标题） | `Debiasing CLIP: Interpreting and Correcting Bias in Attention Heads`, arXiv:2505.17425 |
| 官方仓库 | https://github.com/wj210/CLIP_LTC |
| 分支 / commit | `main` / `5cbacbcbd7c36ce3638a726b49a79f247826379d`（2026-05-16） |
| 许可证 | **MIT License**，Copyright (c) 2024 wj210（见仓库 `LICENSE`） |
| 下载日期 | 2026-11-29（GitHub zip 快照，100 files / 4.0MB） |

> 仓库 README 仍用早期标题 “Debiasing CLIP...”；正式引用用 ICML 2026 标题，代码来源用仓库 URL + commit。

---

## 2. 目录结构（关键）

```text
third_party/CLIP_LTC/
├── compute_prs.py        # 抓每层/每头的 attention 与 MLP 贡献，存 output_dir/<dataset>/<model>.pkl
├── prs_hook.py           # forward hook：CLS token 的头/层贡献
├── main_bg.py            # Waterbirds/CounterAnimal：LTC 选头 + mean ablation + 评估
├── main_gender.py        # GenderBias/FairFace（本课题不用）
├── viz_text.py / viz_img.py
├── dataset/
│   ├── data_utils.py     # 数据集入口；root='../imagenet'
│   ├── binary_waterbirds.py
│   └── ...
├── utils/
│   ├── factory.py        # 模型构建；支持 pretrained='openai' 或 LAION
│   ├── misc.py           # ablate(..., type='mean')；seed_all
│   ├── debias_prompt.py  # Ortho-Cali 文本去偏
│   ├── roboshot.py       # RoboShot 基线
│   └── ...
├── output_dir/           # 预生成文本描述；运行后写 pkl
├── text_descriptions/    # 3498 条通用描述
└── notebook/probe.ipynb  # ERM/JTT/JTC 线性探针
```

---

## 3. 数据路径（已建 junction）

官方默认 `root='../imagenet'`，从仓库根目录找：

```text
third_party/imagenet/waterbirds/waterbird_complete95_forest2water2/metadata.csv
```

本机已建目录 junction：

```text
third_party/imagenet/waterbirds/waterbird_complete95_forest2water2
  -> data/raw/waterbirds
```

换机重建（PowerShell）：

```powershell
New-Item -ItemType Junction `
  -Path "C:\Users\cz\Desktop\Graduation_Project\third_party\imagenet\waterbirds\waterbird_complete95_forest2water2" `
  -Target "C:\Users\cz\Desktop\Graduation_Project\data\raw\waterbirds"
```

> `compute_prs.py --data_path` **不生效**；实际用 `dataset/data_utils.py` 的全局 `root`。

---

## 4. 依赖安装（推荐独立环境 `ltc`，不要污染 `clipbg`）

`requirements.txt` 会把 torch 2.7 降到 2.4、open_clip 2.29 降到 2.23、transformers 4.49 降到 4.44；直接装进 `clipbg` 可能破坏已完成的环境。

在 **Anaconda Prompt**：

```bat
conda create -n ltc python=3.10 -y
conda activate ltc

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124

pip install open_clip_torch==2.23.0 transformers==4.44.2 openai==1.47.0 numpy timm einops ftfy scikit-learn matplotlib seaborn pandas tqdm
```

- **不要装 `vllm`**：只有 `utils/compute_shap.py` 用它；Windows 支持差，Waterbirds 主流程不需要。
- **`openai` 需要安装**：`main_bg.py` 会通过 `utils/roboshot.py` 导入 `openai`；没有 API key 也能跑 Waterbirds 的 RoboShot 分支，只有重新生成 GPT-4 文本描述才需要 key。
- `tqdm` 官方 requirements 没列，但 `compute_prs.py` 会 import，必须装。
- `open_clip_torch` 本仓库代码未直接 import（自带 `utils/model.py`），装它是为对齐官方 requirements；若冲突可先跳过。

自检：

```bat
python -c "import torch, torchvision, transformers, timm, einops, ftfy, sklearn, pandas, tqdm, openai; print(torch.__version__, torch.cuda.is_available())"
```

---

## 5. 运行（Waterbirds）

在 `third_party/CLIP_LTC/` 下：

```bat
python compute_prs.py --dataset binary_waterbirds --model ViT-B-16 --batch_size 16
python compute_prs.py --dataset binary_waterbirds --model ViT-B-16 --batch_size 16 --test
python main_bg.py --dataset binary_waterbirds --model ViT-B-16
```

输出：

- `output_dir/binary_waterbirds/ViT-B-16.pkl` / `_test.pkl`
- `results/binary_waterbirds/ViT-B-16.log`
- `test_imgs/importance/ViT-B-16_binary_waterbirds.png`

> `main_bg.py` 固定读 `./output_dir`，必须在仓库根目录运行。

---

## 6. 关键注意事项

1. **默认模型是 LAION**（ViT-B-16: `laion2b_s34b_b88k`），不是本项目的 OpenAI CLIP。想复现论文数字用 LAION；想套到本项目 OpenAI ViT-B-16，需要改 `compute_prs.py` 的 `model_pretrained_dict` 为 `'openai'`，并让 `load_openai_model` 找到 `data/weights/ViT-B-16.pt`（可复制到 `C:\Users\cz\.cache\clip\ViT-B-16.pt`）。
2. **硬编码头编号不可跨模型复用**：`compute_prs.py` 的 `s_heads`/`y_heads`、`main_bg.py` 的 `textspan_cls_heads` 都是 LAION 上选出来的；换 OpenAI CLIP 必须重新跑 LTC 评分选头。
3. **mean ablation 对齐**：`utils/misc.py` 的 `ablate(..., type='mean')` 把选中头的激活替换为数据集均值，与本项目主操作一致；但注意它是**头级中间激活**，不是最终表征贡献编辑。
4. **许可证**：MIT，可修改/再分发；保留 `LICENSE` 与版权声明。

---

## 7. 2026-11-29 实测结果与已修复问题

**环境**：`F:\anaconda\envs\ltc`，Python 3.10.22，torch 2.4.0+cu124，torchvision 0.19.0+cu124，transformers 4.44.2；CUDA 可用（RTX 4060 Laptop 8GB）。
**本地日志**：`code/results/logs/ltc_smoke_2026-11-29.txt`。

### 7.1 已遇到的问题与修复

| # | 现象 | 原因 | 修复 |
|---|---|---|---|
| 1 | `import torch` 报 `OSError [WinError 126] ... fbgemm.dll or one of its dependencies` | torch 2.4.0 Windows 轮子缺 `libomp140.x86_64.dll` | 把 `torch/lib/libiomp5md.dll` 复制为 `torch/lib/libomp140.x86_64.dll` |
| 2 | torch 能 import 但 NumPy 警告/失败 | ltc 环境装的是 numpy 2.2.6，torch 2.4 用 NumPy 1.x 编译 | `pip install numpy==1.26.4` |
| 3 | 加载 OpenAI 权重时报 `TypeError: isinstance expected 2 arguments, got 3` | `utils/model.py` 第 75 行 `isinstance(l, VisionTransformer,VisionTransformerEdit)` 少了括号 | 改为 `isinstance(l, (VisionTransformer, VisionTransformerEdit))` |
| 4 | `compute_prs.py --batch_size 8` 报 `CUDA out of memory`（尝试分配 10.66 GiB） | 8GB 显存下 spatial head 贡献太大 | 用 `--batch_size 1`（实测可用）；2 可试，8 会 OOM |
| 5 | `import main_bg` 报 `ModuleNotFoundError: No module named 'openai'` | `main_bg.py` → `utils/roboshot.py` 在 import 时用到 `openai` | `pip install openai==1.47.0`；无 API key 也能跑 Waterbirds |

修复命令（在 `ltc` 环境/对应目录执行）：

```bat
:: 1) OpenMP DLL
copy "F:\anaconda\envs\ltc\Lib\site-packages\torch\lib\libiomp5md.dll" ^
     "F:\anaconda\envs\ltc\Lib\site-packages\torch\lib\libomp140.x86_64.dll"

:: 2) NumPy
pip install numpy==1.26.4
```

3) `utils/model.py` 第 75 行手工改为：
```python
if isinstance(l, (VisionTransformer, VisionTransformerEdit)):
```

### 7.2 实测通过项

- **OpenAI ViT-B-16 权重加载**：149.6M 参数，12 层 × 12 头；输出 `representation (1,512)`。
- **prs_hook 前向**：`attns (1,12,197,12,512)`、`mlps (1,13,512)`，全部 finite。
- **官方 `compute_prs.py`**：在 val 子集 16 张、`--batch_size 1` 下跑通；输出
  `output_dir/binary_waterbirds/ViT-B-16_val.pkl`（约 5.1 MB），约 3.4 it/s。
- **官方 `main_bg.py`**：用上述 16 张 pkl 做最小冒烟，跑通 `MAIN_BG_SMOKE_OK`，输出 `results/binary_waterbirds/ViT-B-16.log`。
  **注意：16 张子集的 WGA/准确率没有统计意义，只验证流程。**
- **数据路径**：junction 生效，`BinaryWaterbirds` 正常读到 `metadata.csv` 与图片；四组计数 467/466/133/133（val）。

### 7.3 补充结果与尚未执行

- **官方默认 LAION 权重**：已单独测试 4 张 val 图，`laion2b_s34b_b88k` 下载/加载成功，`LAION_SMOKE_OK`，149.6M 参数；首次下载经 HF，遇到一次 SSL 证书重试后成功。
- **`main_bg.py`**：冒烟已跑通；完整 train/val + test 流程未跑（需要完整 pkl）。
- 完整 `compute_prs.py`（train 4,795 + test 5,794）在 8GB 上按 batch 1 预计约 50 分钟、pkl 约 4GB；需要时再跑。

### 7.4 2026-11-29 OpenAI PRS 全量生成 + 动态选头评估（**参照；非论文主线**）

> **口径修正（2026-12-01）**：**论文主线 = LAION `laion2b_s34b_b88k`**（官方默认；
> 见 `docs/13`、`docs/14`、W04）。本节是 **OpenAI 权重**上的 PRS 全量生成与
> **LTC-MA 方法动态选头**评估，只作**参照/骨干敏感性**，不进论文主表；头集合在 OpenAI
> train pkl 上重新选出，**不是 LTC 论文的固定头**，因此不是论文数值复现。且 18 号脚本
> 在 pkl 上做的是 **PRS 表征贡献编辑**（线性重算），不等价于前向中间激活 mean ablation；
> MA 结论以 21/23 号脚本为准。

**已完成**
- `compute_prs.py` 已把 `model_pretrained_dict['ViT-B-16']` 改为 `'openai'`；
- **val 全量** 1,199 张 PRS 完成：`output_dir/binary_waterbirds/ViT-B-16_val.pkl`（368 MB）；
- val pkl 内 `classifier` 已换成历史项目 prompt（`"a photo of a {class}."`；任务书未规定）的文本向量（`_classifier_task_prompt.npy`，512×2）；替换后 val 基线 79.32% / WGA 21.05%，与 B0 完全一致。
  **注意**：train/test pkl 自带的分类器仍是官方默认的**无冠词 prompt** `A photo of {class}`；
  评估时必须显式传 `--classifier-npy`，否则 test baseline 会变成 74.91/40.34。
- 稳定性设置：`OMP_NUM_THREADS=1`、`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64`、`--batch_size 1 --num_workers 0`。

**未完成 / 已知问题**
- ~~train pkl 保存 OOM~~ → **2026-11-30 已修复**：`compute_prs.py` 改为预分配 `np.empty((N,)+shape)` 并逐 batch 填入，train 重跑成功，25:12（3.17 it/s），`ViT-B-16.pkl` 1.5 GB，形状 `(4795,12,12,512)` / `(4795,13,512)`，全部 finite。
- **test** 5,794 张已完成（32:35，1.86 GB）。
- 选头与评估用 `code/scripts/18_ltc_repro_eval.py --select-split train --splits val test --classifier-npy _classifier_task_prompt.npy`；结果：train 选 3 头 `[(11,3),(11,9),(9,6)]`；val baseline 79.32/21.05 → 贡献编辑 80.98/25.56；test baseline 79.39/23.52 → 贡献编辑 81.50/28.82；随机同 k 更低。结果在 `code/results/csv/ltc_repro.csv`。

**状态**：OpenAI PRS 全量生成与 LTC-MA 动态选头评估完成（2026-11-30）；**不是 LTC 论文数值复现**。
