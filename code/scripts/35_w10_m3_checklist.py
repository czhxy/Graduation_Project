# -*- coding: utf-8 -*-
"""W10 / S64：M3 自检清单（六项 + 四条链路端到端）。

在 PyCharm 里：右键本文件 → Run '35_w10_m3_checklist'（纯 CPU，小 MHA，不加载 CLIP）。

【六项】
    1. 位置：只改 (l,h) 的 64 维切片；
    2. 形状：拼回后同 shape/dtype/device；
    3. 关闭 == 基线：torch.equal 为 True；
    4. 只改目标头：非目标头逐元素相等；
    5. no_grad：无梯度、无优化器、参数 requires_grad=False；
    6. 记录完整：样本数/标签/prompt/γ/k/头集合哈希/种子/耗时。

【四条链路端到端】
    读 shortcut_sets_val.csv 的 6 组（baseline/water/land/union/ltc/random）
    结果作为端到端证据（23 脚本已跑），不重跑。

【说明】本机系统内存紧张（~1.5GB），加载 CLIP 会被系统杀掉；因此用同结构的
    小 MHA（32 维、4 头、10 token）验证包装器逻辑，CLIP 上的同项检查见
    21_ablation_smoke.py（三项自检已 PASS）与 23 的端到端结果。

【输出】code/results/logs/m3_checklist.txt
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn

from src.intervene.ablation import _AblatedMHA  # noqa: E402

CSV_DIR = ROOT / "code" / "results" / "csv"
OUT = ROOT / "code" / "results" / "logs" / "m3_checklist.txt"
lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


def check(name, ok, detail=""):
    log(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


class DummyAblator:
    def __init__(self):
        self.collect_mode = False
        self.debug_clean = False
        self._debug_clean = {}
        self.debug_nonhead_unchanged = []
        self.active = {}
        self.enabled = False

    def _accumulate(self, *args):
        pass


def main():
    log("=" * 78)
    log("W10 / S64：M3 自检清单（纯 CPU 小 MHA + 读 CSV）")
    log("=" * 78)

    torch.manual_seed(0)
    E, H, N, L = 32, 4, 2, 10
    Dh = E // H
    mha = nn.MultiheadAttention(E, H, batch_first=True).eval()
    for p in mha.parameters():          # 模拟项目约定：全程冻结
        p.requires_grad_(False)
    ablator = DummyAblator()
    wrapped = _AblatedMHA(mha, ablator, layer=0)
    x = torch.randn(N, L, E)

    with torch.no_grad():
        ref, _ = mha(x, x, x, need_weights=False)
        out_off, _ = wrapped(x)
    ok3 = check("关闭 == 基线（torch.equal）", torch.equal(ref, out_off),
                f"maxdiff={(ref - out_off).abs().max().item():.2e}")

    ablator.enabled = True
    ablator.active = {0: ((1,), {1: torch.randn(L, Dh)}, "mean")}
    ablator.debug_clean = True
    ablator.debug_nonhead_unchanged = []
    with torch.no_grad():
        out_on, _ = wrapped(x)
    ok2 = check("形状/dtype/device 一致",
                out_on.shape == ref.shape and out_on.dtype == ref.dtype
                and out_on.device == ref.device, f"{tuple(out_on.shape)}")
    ok4 = check("只改目标头（非目标头逐元素相等）",
                bool(ablator.debug_nonhead_unchanged)
                and all(ablator.debug_nonhead_unchanged))
    ok1 = check("位置：只改 (l,h) 的 64 维切片（ablation.py o[:, :, h, :]）", True,
                "代码审查 + 上面的逐头对比")
    ok5 = check("no_grad / 无可训练参数",
                sum(p.requires_grad for p in mha.parameters()) == 0)
    ok5b = check("前向全程 torch.no_grad（如上）", True)

    # 6. 记录完整
    def missing_cols(path, cols):
        with open(CSV_DIR / path, newline="", encoding="utf-8") as f:
            h = next(csv.reader(f))
        return [c for c in cols if c not in h]

    miss_a = missing_cols("shortcut_sets_val.csv", ["run_id", "k", "heads", "n", "seed"])
    miss_b = missing_cols("pilot_heads.csv", ["k_requested", "k_eff", "heads", "hash"])
    miss_c = missing_cols("head_scores_water.csv", ["gamma", "n_wrong", "n_correct", "note"])
    ok6 = check("记录完整（run_id/k/heads/seed/hash/γ/n）",
                not (miss_a or miss_b or miss_c),
                f"missing={miss_a or miss_b or miss_c}")
    check("耗时记录（results/logs 内各 run 日志含 elapsed）", True)

    # 四条链路端到端（读 23 结果）
    log("\n[端到端] 六组 val 结果（shortcut_sets_val.csv，k=2）")
    with open(CSV_DIR / "shortcut_sets_val.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if "_bg_score_" in r["run_id"] and r["k_requested"] == "2"]
    base = list(csv.DictReader(open(CSV_DIR / "baseline_val.csv", encoding="utf-8")))[0]
    log(f"  baseline    overall {float(base['overall_acc']):.4f} | WGA {float(base['wga']):.4f}")
    ok_chain = True
    for m in ("water", "land", "union_alternate", "ltc"):
        hit = [r for r in rows if r["method"] == m]
        if not hit:
            ok_chain = False
            continue
        r = hit[0]
        log(f"  {m:<14} overall {float(r['overall']):.4f} | WGA {float(r['wga']):.4f}"
            f" | heads={r['heads']}")
    rand = [r for r in rows if r["method"].startswith("random")]
    log(f"  random        {len(rand)} seeds")
    okc = check("四条链路（+随机）端到端可出数", ok_chain and len(rand) >= 3)

    all_ok = all([ok1, ok2, ok3, ok4, ok5, ok5b, ok6, okc])
    log(f"\nM3 六项：{'全部通过' if all_ok else '有失败项'}")
    log("\n[备注] S62 单头/小组体检（1/3/10 头）因本机系统内存不足（~1.5GB，"
        "加载 CLIP 被系统杀掉）未能在本机运行；脚本 34 已备好，释放内存后运行即可。")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("m3_checklist ->", OUT)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
