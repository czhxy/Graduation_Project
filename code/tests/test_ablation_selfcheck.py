# -*- coding: utf-8 -*-
"""单元测试：`_AblatedMHA` 的消融逻辑（CPU，小维度，不加载 CLIP）。

在 PyCharm 里：右键本文件 → Run 'test_ablation_selfcheck'。

覆盖：
    1. 无干预时包装器输出与原 nn.MultiheadAttention 一致（< 1e-5）；
    2. mean ablation 只改目标头（非目标头 bitwise 不变）；
    3. zero / scale 消融生效（输出与无干预不同）；
    4. 包装器输入形状/输出形状不变。
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from src.intervene.ablation import _AblatedMHA  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


class DummyAblator:
    """提供 _AblatedMHA 需要的属性。"""
    def __init__(self):
        self.collect_mode = False
        self.debug_clean = False
        self._debug_clean = {}
        self.debug_nonhead_unchanged = []
        self.active = {}
        self.strengths = {}
        self.enabled = False

    def _accumulate(self, *args):
        pass


torch.manual_seed(0)
E, H, N, L = 32, 4, 2, 10
Dh = E // H
mha = nn.MultiheadAttention(E, H, batch_first=True).eval()
ablator = DummyAblator()
wrapped = _AblatedMHA(mha, ablator, layer=0)
x = torch.randn(N, L, E)

with torch.no_grad():
    ref, _ = mha(x, x, x, need_weights=False)
    out, _ = wrapped(x)
check("开关关闭：包装器与原模块逐位相等（torch.equal）",
      torch.equal(ref, out), f"maxdiff={(ref - out).abs().max().item():.2e}")
check("形状不变", out.shape == x.shape, f"{tuple(out.shape)}")

# mean ablation：目标头 1，均值 (L, Dh)
target = (1,)
mean = torch.randn(L, Dh)
ablator.enabled = True
ablator.active = {0: (target, {1: mean}, "mean")}
ablator.debug_clean = True
ablator.debug_nonhead_unchanged = []
with torch.no_grad():
    out_mean, _ = wrapped(x)
check("mean ablation 改变输出", not torch.equal(out_mean, out))
check("mean ablation 非目标头不变",
      bool(ablator.debug_nonhead_unchanged)
      and all(ablator.debug_nonhead_unchanged),
      f"checks={ablator.debug_nonhead_unchanged}")

with torch.no_grad():
    for alpha in (0, 0.25, 0.5, 0.75, 1):
        ablator.strengths = {(0, 1): alpha}
        part, _ = wrapped(x)
        check(f"均值消融强度 {alpha}", torch.allclose(
            part, torch.lerp(out, out_mean, alpha), atol=1e-6))
ablator.strengths = {}

# zero ablation
ablator.active = {0: (target, None, "zero")}
ablator.debug_clean = False
with torch.no_grad():
    out_zero, _ = wrapped(x)
check("zero ablation 改变输出", not torch.equal(out_zero, out))
check("zero 与 mean 不同", not torch.equal(out_zero, out_mean))

# scale ablation
ablator.active = {0: (target, 0.5, "scale")}
with torch.no_grad():
    out_scale, _ = wrapped(x)
check("scale ablation 改变输出", not torch.equal(out_scale, out))

# 清除干预后恢复
ablator.active = {}
ablator.enabled = False
with torch.no_grad():
    out_restore, _ = wrapped(x)
check("清除干预后恢复原输出", torch.equal(out_restore, out))

print(f"\n结果：{'全部通过' if not fails else '失败 ' + str(fails)}")
sys.exit(1 if fails else 0)
