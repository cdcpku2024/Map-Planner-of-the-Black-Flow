# §4　风险与稳健性（D）

CE-激进在全部地图和阴间图上的均分最高，分别为 **8.47** 和 **7.23** 分。CE-稳健的失败率最低（**3.73%**），最差一成的均分最高（**2.41** 分）。这两种“稳健”对应不同的问题。抽到同一批低质量地图时看阴间图均分，关心自己最糟的 300 局时看下尾均值。

[§4 正文与表 4-1](../final_report/section_4_compact.md) · [全组符号](../final_report/notation_table.md) · [报告大纲](../schema.md) · [估计原理](../theory.md)

![图 4-1　五种策略的平均收益、下尾表现与两组配对差](fig_risk_return.png)

## 复现与测试

在仓库根目录执行。需要 Python 3.10+、NumPy、SciPy、Matplotlib 3.7+，以及 Microsoft YaHei、Noto Sans CJK SC、PingFang SC 或 SimHei 等中文字体。直接读取已有数据即可复现本节，无需重新运行模拟器。

```powershell
python -m pip install numpy scipy "matplotlib>=3.7"
python variance_analysis/shared_inference.py
python -m unittest -v risk_analysis.test_risk_analysis
python -m risk_analysis.risk_analysis
```

[分析入口](risk_analysis.py) 默认读取下表中的正式数据，采用共享参数 `--bootstrap 4000 --seed 20261208`，在本目录更新四张 PNG、两张 CSV 和一个 JSON。可用 `--out-dir` 指定另一个输出目录。Windows 上脚本在输出目录下创建普通暂存目录，让结果文件继承项目的读取权限。可直接点击下方图名，或在 Markdown 预览中查看图片。

| 数据 | 正式批次与检查 |
|---|---|
| [逐局收益](../sim_v2_one_layer/results.csv) | 150 张图 × 20 个评估种子（0–19）。检查地图键、事件唯一性、五组收益与 `success_*`、零分与失败的一致性，以及同局 Oracle 上界 |
| [逐图质量](../sim_v2_one_layer/map_quality.csv) 和 [批次记录](../sim_v2_one_layer/summary.json) | 地图种子 1000–1149。核对样本规模、策略集合、`top_k=3` 和每图标定次数 |
| [逐种子标定值](../quality_analysis/q_seed_samples.csv) | B 提供的 150 × 20 条记录。逐图核对种子 20–39、与评估种子不重叠、无缺失和重复，复算均值与 `Q_mean` 的差异须在存储舍入误差内 |

分析其他并行 v2 批次时，配套传入 `--results` 和 `--q-file`。可用 `--q-samples` 传入该批次的逐种子标定表。省略此参数时，自定义批次跳过标定重抽，仍生成四张图。下面的快速检查只使用 `small_k3`，不会覆盖正式结果。

```powershell
python -m risk_analysis.risk_analysis --results sim_v2_one_layer/small_k3/results.csv --q-file sim_v2_one_layer/small_k3/map_quality.csv --bootstrap 40 --out-dir risk_analysis/small_check
```

## 指标和区间怎样读

- **阴间图均分。** 每图一票，按 $\hat Q(M_m)$ 的经验左四分位数划分，边界并列全收。正式阈值为 10.15，边界上有 4 张，共 39 张（26%），与 [B 的阴间图名单](../quality_analysis/q_table.csv) 完全一致。模拟器导出的 `tier` 使用去重后的质量值计算分位数，新批次可能不同。换用 $\hat Q_1$ 得到 38 张，均在原来的 39 张中。
- **下尾均值。** 每种策略分别对 $R_{m,j,t}$ 取 5% 和 10% 左分位。下尾均值取最差 10% 的概率质量，分界分数并列时只计入补足 10% 所需的部分。正式批次等价于对最低的 300 个分数求均值。仿真汇总的 `cvar95` 取最差 5%，与此处的 `cvar_10` 不同。标准差描述单局得分的离散程度。
- **主图的均值区间。** 先对每图的 20 个事件取均分，再按地图求 $t$ 区间。差值直接用逐图配对差。总体自由度为 149，固定的阴间图组为 38。两组总体配对结果与 [A 的配对表](../variance_analysis/pairwise_crn_tests.csv) 一致，阴间图均分与区间和 [B 的表 3-1](../quality_analysis/conditional_means_tiers.csv) 一致。
- **整图重抽。** 使用 [共享推断模块](../variance_analysis/shared_inference.py) 的同一组地图索引。每次保留被抽中地图的全部评估事件和策略，重新计算质量阈值、下尾、通关率和贡献项。下尾均值差是两个下尾均值相减。区间取 2.5% 和 97.5% 分位点。所有风险区间均为逐项区间，整数分数和零分堆积时须结合边界频率解读。
- **标定敏感性。** 另按 [B 的抽样顺序](../quality_analysis/q_stability_raw.py) 仅在每张图内重抽 20 个标定种子，重估质量并保留与质量表相同的四位小数，再按上述左四分位数分组。4,000 次重分组中，原阴间图平均有 **92.5%** 留在该档，组内图数的中间 95% 范围为 **38–41 张**。这项检查固定了地图与评估得分，范围只反映标定误差对分组的影响。

## 两组配对结果

差值方向统一为 CE-稳健减去表中对照策略。通关率差以百分点计，其余均以战力分计。均分差使用地图级 $t$ 区间，下尾均值差使用整图配对 bootstrap 区间。

| 对照策略 | 总体均分差 [95% CI] | 下尾均值差 [95% CI] | 通关率差 | 通关率项 | 通关均分项 |
|---|---:|---:|---:|---:|---:|
| CE-均衡 | −0.72 [−0.94, −0.49] | +0.18 [−0.92, 1.25] | +1.00 | +0.08 | −0.80 |
| 贪心 | −0.21 [−0.53, 0.11] | +1.29 [−0.20, 2.66] | +3.67 | +0.29 | −0.50 |

第一行是预先指定的比较。第二行承接 [§2 的均值检验](../final_report/section_2_PartA-by%20cml.md)，属于探索性分析。两组的下尾区间都跨过零。五策略池剔除固定后，总体均分极差从 3.58 缩至 1.20，下尾均值极差从 2.41 缩至 1.29。保留策略的逐局得分和配对差不变。

## 结果文件

| 文件 | 内容 |
|---|---|
| [risk_table.csv](risk_table.csv) | 每策略一行。含总体、两种阴间图口径与通关指标。`*_lo/hi` 为整图重抽区间，`*_t_lo/hi` 为固定成员的地图级 $t$ 区间 |
| [pair_decomposition.csv](pair_decomposition.csv) | 两对策略 × 三个范围（`overall`、`bad_q3`、`bad_q1`）× 六个指标。两项贡献之和等于未舍入的均分差。`success_rate_diff` 存概率差。`ci_low/high` 为整图重抽端点，`t_ci_low/high` 仅用于均分差，`bootstrap_valid` 记录有效重抽次数 |
| [risk_summary.json](risk_summary.json) | 样本量、种子、分组图号与并列数、分位点概率质量、下尾归零频率、策略池极差和标定敏感性 |

## 补充图

[逐局收益的经验累积分布](fig_reward_cdf.png) 给出全部分数和低分区间。横轴为 0 时的高度就是失败率。

![全部收益与下尾放大](fig_reward_cdf.png)

[总体与阴间图表现](fig_bad_map_performance.png) 的前两栏每次整图重抽后重新分组。第三栏仅重抽标定种子，横轴为重新分组后的均分减原阴间图均分。

![总体和阴间图的得分、通关率及标定敏感性](fig_bad_map_performance.png)

[CE-稳健减 CE-均衡的均值差分解](fig_ce_decomposition.png) 展示两项贡献和总差，三者均给出整图重抽区间。

![总体与阴间图的均值差分解](fig_ce_decomposition.png)
