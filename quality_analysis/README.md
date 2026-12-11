# 地图质量 Q(M)、条件期望与排序反转（quality_analysis）

本目录对应报告 §3.1：以 `sim_v2_one_layer/map_quality.csv` 的 `Q_mean`（top-3 口径）为公共横轴，估计五个策略的条件期望曲线 \(f_j(x)=E[R_{m,j,\cdot}\mid Q(M)=x]\)，并检验策略排序是否随地图质量反转。

Q(M) 直接读取仿真方已给出的 20 个独立 Q 种子结果，不重复计算 Oracle；收益来自 `results.csv` 的 20 个评估事件种子，两者不重叠。

## 文件

| 文件 | 内容 |
|---|---|
| `quality_analysis.py` | 全部分析脚本（读表、分箱条件均值、反转检验、bootstrap、出图） |
| `section_3_1.md` | §3.1 正文稿（含图 3-1、表 3-1 题注） |
| `q_table.csv` | 150 张图的 Q(M)、q_se、档位 |
| `conditional_means.csv` | Q 等频 7 档下各策略条件均值与 95% 区间 |
| `conditional_means_tiers.csv` | 阴间/普通/天胡三档汇总 |
| `reversal_tests.csv` | 10 对策略的反转检验（斜率、OLS t、cluster bootstrap、Holm） |
| `reversal_tests_pool4.csv` | 去掉固定路线后的 6 对敏感性检验（§3.1 第四条局限） |
| `table_quality.md` | Q 分布与测量精度（支撑表，正文未引用） |
| `table_tiers.md` | 表 3-1 三档条件均值（正文表） |
| `quality_summary.json` | 上述结果的完整数值 |
| `quality_curves.png` | 图 3-1 两联图：(a) 条件均值曲线；(b) 排序反转检验 |
| `conditional_variance_bins.csv` | §3.2 接口：同一套 7 档分箱下 \(V_S\)、\(V_U\)、\(\eta_S\) 的档内均值与 95% \(t\) 区间（源：`sim_v2_one_layer/per_map_metrics.csv`） |
| `quality_curves3_preview.png` | 图 3-1 三联预览：(a)(b) 为 §3.1 面板，(c) 为 §3.2 接口预览（最终版由 §3.2 替换） |
| `plot_section3.py` | 生成 `conditional_variance_bins.csv` 与三联预览，分箱与 `quality_analysis.py` 完全一致 |
| `audit_section_3_1.py` | §3.1 正文数字断言（b_work 布局 109 项；仓库布局 106 项，Q1 稳健性检查依赖本地运行目录） |
| `number_audit.md` | 上述审计的输出：109/109 通过 |
| `q_stability.py` | Q 测量噪声下的 7 档稳定性（正态近似，读 `map_quality.csv`，秒级） |
| `q_stability.json` | 上述正态近似的结果 |
| `q_stability_raw.py` | 逐种子非参数版：重跑 150 图 × 20 个 Q 种子的 top-3 求解（约 30 min，20 进程），再做整图重抽样；输出 `q_seed_samples.csv` 与 `q_stability_raw.json` |
| `q_seed_samples.csv` | 150 × 20 的逐种子 Q3 值（事件种子 20–39） |
| `q_stability_raw.json` | 非参数重抽样结果，并与 `q_stability.json` 逐项对照 |

## 复现

在仓库根目录执行：

```bash
python quality_analysis/quality_analysis.py \
  --results sim_v2_one_layer/results.csv \
  --q-file sim_v2_one_layer/map_quality.csv \
  --rep-col event_seed \
  --strategy-cols oracle,ce_conservative,ce_balanced,ce_aggressive,fixed,greedy \
  --out-dir quality_analysis --bins 7 --bootstrap 4000 --seed 20261208
```

脚本只依赖 numpy/scipy/matplotlib，读取仿真输出，不调用模拟器。

4 策略池敏感性检验（去掉固定路线，输出 6 对比较）：

```bash
python quality_analysis/quality_analysis.py \
  --results sim_v2_one_layer/results.csv \
  --q-file sim_v2_one_layer/map_quality.csv \
  --rep-col event_seed \
  --strategy-cols oracle,ce_conservative,ce_balanced,ce_aggressive,greedy \
  --out-dir quality_analysis_pool4 --bins 7 --bootstrap 4000 --seed 20261208
```

把 `quality_analysis_pool4/reversal_tests.csv` 改名或直接对照 `reversal_tests_pool4.csv`。

§3 合并用的接口文件（在仓库根目录）：

```bash
python quality_analysis/plot_section3.py \
  --quality-dir quality_analysis --metrics sim_v2_one_layer/per_map_metrics.csv \
  --out-dir quality_analysis
```

```bash
python quality_analysis/audit_section_3_1.py
```

§3.1 正文的逐项数字核对见 `number_audit.md`；仓库布局下会自动跳过 3 项依赖本地 Q1 运行的检查。

Q 的分档稳定性（§3.1 测量精度段）：

```bash
python quality_analysis/q_stability.py
```

上式用 `Q_mean ± Q_se` 的正态近似。复核版重跑逐种子 Oracle（约 30 min，20 进程）后按经验分布重抽：

```bash
python quality_analysis/q_stability_raw.py
```

脚本在 `repo_latest/sim_v2_one_layer` 或仓库根的 `sim_v2_one_layer` 下自动定位 `map_quality.csv`。

## 主要结果

- Q(M) 均值 10.86，标准差 1.06，范围 7.55–13.60；q_se 均值 0.154，可靠性 \(1-\overline{q_{se}^2}/\mathrm{Var}(Q)=0.976\)。
- Q 的测量误差不影响 7 档划分的解读：以 Q_mean ± Q_se 正态近似重抽 4000 次，77.1% 的地图保持原档，极阴间与极天胡保持率 89.8%（95% 区间 81.8–95.5%）与 94.2%（85.7–100%），跨两档以上仅 0.5%，随机重排基线同档率 14.3%；逐种子经验分布重抽复核一致（77.9%、89.9%、94.7%）。
- 五策略条件均值都随 Q 上升；极阴间到极天胡，CE-激进 7.18→9.26，CE-均衡 6.54→8.84，CE-稳健 6.02→8.15，贪心 6.17→8.92，固定 4.45→5.90。
- CE-激进在 7 档中的 6 档居首（第 2 档 CE-均衡 7.63 略高于 7.31）；固定路线 7 档全部垫底。
- 固定路线对 Q 的回归斜率 0.29，明显低于 CE 系（0.64–0.68）与贪心（0.71），即固定路线利用地图质量的能力最弱。
- 10 对策略的反转检验中，未校正 p<0.05 的 3 对全部涉及固定路线；Holm 校正后最小 p=0.233，没有确认任何排序反转。
- 去掉固定路线、只看 4 个自适应策略的 6 对比较：斜率全部在 ±0.07 内（原始 p≥0.64，Holm 全部为 1），无一符号翻转，即上述方向性证据完全来自固定路线这一极端策略。

## 口径与局限

- Q 为 top-3 均值口径（每图 20 个独立 Q 种子，每个种子取前 3 条不同路线的均值）；改用单条最优（k=1）口径时结论不变（斜率方向一致，最小 Holm p=0.253），见 quality_out_v2_q1 的稳健性运行。
- 每档 21–22 张图、每策略每档 420–440 局；条件均值 95% 区间宽度约 0.4–1.3 分，档间差异小于区间宽度的比较应谨慎。
- 每图 20 个评估事件对单图收益的估计仍有测量误差，分箱只能部分平滑。
- 反转判定采用“斜率显著 + 两端符号翻转”的双重标准；Holm 校正对 10 对检验偏保守。
