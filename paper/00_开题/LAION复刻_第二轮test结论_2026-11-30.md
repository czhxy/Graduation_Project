# LAION 复刻 LTC · 第二轮 test 结论（推荐 MA+KI 配置）

> **日期**：2026-11-30 23:45（Asia/Shanghai）
> **性质**：用户确认后的**第二次 test 评测**（预注册，只评一次）；round1 已冻结在 `LAION复刻_第一轮结论_2026-11-30.md`，两轮分开报，不混表。
> **口径**：LAION `laion2b_s34b_b88k` + 论文 prompt `A photo of a {class}` + 官方 CLIP_LTC 实现。

## 1. 配置（MA + KI 都做了）

- **MA**：`bias_heads = dynval P_S = [(10,10),(11,6),(11,3)]`，头贡献替换为数据集均值；
- **KI**：`target_heads = paper Z_Y = [(11,5),(10,2)]`，官方 `rs_ortho(mode='accept', accept_no=2)`；
- 顺序：先 MA 再 KI，同一份 PRS 求和分类；
- run_id：`20261130_laion_ltc_select-val_eval-test_accept2_seed42_test_round2_ki_best`。

## 2. 第二轮 test（5,794）

| 方法 | WG | Avg | Gap |
|---|---|---|---|
| Baseline | 58.85 | 75.46 | 16.61 |
| MA-dynamic（dynval bias） | 70.72 | 79.05 | 8.33 |
| LTC-dynamic（dynamic target, accept2） | 59.19 | 78.86 | 19.67 |
| KI-only-dynamic | 55.92 | 78.53 | 22.61 |
| Random-MA（3 seeds 均值） | 59.61 | 75.78 | 16.17 |
| MA-paper | 68.07 | 78.86 | 10.79 |
| LTC-paper（paper target, accept2） | 71.35 | 78.55 | 7.19 |
| **LTC-dynbias+paperZ（推荐）** | **73.13** | **78.56** | **5.44** |

## 3. 与第一轮 test 对比（同一 test，不同配置）

| 方法 | 第一轮 WG / Avg | 第二轮 WG / Avg | 变化 |
|---|---|---|---|
| Baseline | 58.85 / 75.46 | 58.85 / 75.46 | 0 |
| MA-dynamic | 70.72 / 79.05 | 70.72 / 79.05 | 0 |
| LTC-dynamic | 69.63 / 78.25（accept0） | 59.19 / 78.86（accept2） | −10.44 / +0.61 |
| LTC-paper | 67.72 / 75.63（accept0） | 71.35 / 78.55（accept2） | **+3.63 / +2.92** |
| 推荐 LTC-dynbias+paperZ | —（未跑） | **73.13 / 78.56** | 相对 MA **+2.41 / −0.49** |

**结论**：
1. `accept_no=2` + **论文两个 Z_Y 头** 在 test 上也有效：WG 73.13，比 MA（70.72）**+2.41pp**，比第一轮 LTC-dynamic（69.63）**+3.50pp**。
2. 代价是 Avg 从 79.05 降到 78.56（−0.49pp），属于“抬最差组、让多数组分”的预期 trade-off。
3. `dynamic target` 配 accept2 在 test 上崩到 59.19，进一步说明**目标头必须是论文的 `[(11,5),(10,2)]`**。

## 4. 分组变化（推荐配置 vs MA-dynamic）

| 组 | MA-dynamic | 推荐 LTC | 变化 |
|---|---|---|---|
| waterbird_on_water | 80.69 | 87.54 | +6.85 |
| waterbird_on_land（原最差组） | 70.72 | 83.80 | **+13.08** |
| landbird_on_land | 85.28 | 79.96 | −5.32 |
| landbird_on_water（新最差组） | 74.72 | 73.13 | −1.59 |
| **WG** | **70.72** | **73.13** | **+2.41** |

KI 把原来的最差组 `waterbird_on_land` 抬了 13.08pp，但压低了 `landbird_on_land`；新的最差组变成 `landbird_on_water`。论文中应把这一点写成“收益与代价”，不能只说提升。

## 5. 与论文表 1（ViT-B/16）对照

| 方法 | WG | Avg | Gap |
|---|---|---|---|
| 论文 ZS | 49.7 | 72.1 | 22.4 |
| 论文 LTC（第一行） | 61.8 | 72.0 | 10.2 |
| 论文 LTC\*（第二行，疑似主结果） | 73.3 | 74.6 | 1.3 |
| 本快照 Baseline | 58.85 | 75.46 | 16.61 |
| 本快照推荐 LTC | **73.13** | **78.56** | 5.44 |

> Baseline 比论文 ZS 高 9.2pp，绝对数字不能逐位对齐；但推荐 LTC 的 WG 73.13 已接近论文主结果 73.3，Avg 78.56 高于论文 74.6。相对增益方向一致。

## 6. 复现命令

```bash
F:/anaconda/envs/ltc/python.exe code/scripts/40_ltc_laion_repro.py \
  --select_split val --eval_split test --head_source both \
  --accept_no 2 --random_seeds 42,43,44 --run_suffix test_round2_ki_best
```

## 7. 纪律

- test 至此共评 **2 次**：round1（预实验，dynamic target/accept0）与 round2（预注册，推荐配置）；**不再有第三次**，除非重新登记并由用户确认。
- 第一轮结果冻结文件：`paper/00_开题/LAION复刻_第一轮结论_2026-11-30.md`；CSV 快照 `code/results/csv/laion_ltc_repro_round1.csv`。
- 本轮 CSV 行：`code/results/csv/laion_ltc_repro.csv` 中 run_id 含 `test_round2_ki_best` 的 11 行。
