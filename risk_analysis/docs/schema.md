# 随机游戏中运气与策略选择的定量研究

《概率与数理统计》课程项目以《明日方舟》黑流树海的单层 v2 仿真为对象。让五种策略在同一张地图上经历同一份事件抽签，比较终局战力。报告依次讨论收益方差来自哪里、地图质量如何影响策略价值，以及平均得分与低分风险能否兼顾。

[游戏规则与参数](game.md) · [数学推导](theory.md) · [全组符号与编号](final_report/notation_table.md) · [正式实验说明](sim_v2_one_layer/README.md)

## 一、报告结构与当前材料

五页预算包括摘要、图表和参考文献。沿用分工稿的 #1、#2、#3、#5。§3.1 与 §3.2 合用图 3-1，§4 正文保留一图一表，补充图随代码提供。

| 位置 | 研究问题与正文 | 图表 | 建议篇幅 |
|---|---|---|---:|
| 摘要与 §1 | [规则、策略和配对设计](game.md) | 交代单层规则、得分与抽样单位 | 0.75 页 |
| §2 · A | [方差分解与统计推断](final_report/section_2_PartA-by%20cml.md) | [表 2-1](variance_analysis/table_variance.md) · [图 2-1](variance_analysis/fig_2_1_variance_crn.png) | 1 页 |
| §3.1 · B | [地图质量与条件期望](final_report/section_3_1_compact.md) | [表 3-1](quality_analysis/table_tiers.md) · 图 3-1(a)(b) | 0.75 页 |
| §3.2 · C | [条件方差与策略重要性](final_report/section_3_2_compact.md) | [表 3-2](section3_2_outputs/table_3_2.md) · [图 3-1 三联图](section3_2_outputs/quality_curves3_final.png) | 0.75 页 |
| §4 · D | [风险与稳健性](final_report/section_4_compact.md) | [表 4-1 数据](risk_analysis/risk_table.csv) · [图 4-1](risk_analysis/fig_risk_return.png) | 1.25 页 |
| §5 | 结论、局限与参考文献 | 说明策略池、地图分布、信息权限与估计误差的影响 | 0.5 页 |

§3 合稿可选用[五页压缩稿](final_report/section_3_compact_draft.md)或[详细合稿](final_report/section_3_merged_draft.md)。正文中 $m$ 标记地图 $M_m$，$j$ 标记策略 $S_j$，$t$ 标记局内事件 $U_t$。单局得分记为 $R_{m,j,t}=R(M_m,S_j,U_t)$。三档统一写作 $G(M)\in\{\mathrm{L},\mathrm{M},\mathrm{H}\}$，分别称阴间图、普通图和天胡图。

## 二、共同实验设计

### 2.1 游戏与策略

- 单层 5×7 网格，起点 `(2, 0)`、出口 `(2, 6)`。14 个有效节点包括 8 个战斗、4 个不期而遇、2 个商店。初始 12 AP、8 HP、3 战力。每步沿网格轴向走一格，消耗 1 AP。存活到达出口时得分为出口战力，失败计零，全部失败局保留。
- 主分析令 $K=5$，等权比较 CE-稳健、CE-均衡、CE-激进、固定、贪心。三种 CE 逐步重规划，固定开局规划一次，贪心逐步选择目标。四种自适应策略池剔除固定，作为敏感性分析。Oracle-C 预知完整地图和事件，用于独立标定与逐局上界校验，不计入普通策略池。
- 地图种子固定布局、节点类型及战斗难度。每个地图和事件种子的组合预抽不期而遇、伏击和商店货架。五种策略共用同一份潜在事件，路线决定哪些结果实际触发。未探明节点的估值使用先验，但候选筛选能识别商店。具体信息权限和交易行为见[策略实现](game.md#4-策略实现与参数)。

### 2.2 从种子到数据表

正式批次由 [run_parallel.py](sim_v2_one_layer/run_parallel.py) 生成。$N=150$ 张地图的 `map_seed` 为 1000–1149，每图有 $T=20$ 个评估事件（0–19），共 3,000 个配对环境、15,000 个普通策略对局。每图另用 20 个事件（20–39）标定质量。各图等权，评估与标定使用互不重叠的种子。

| 交接物 | 关键字段和用途 |
|---|---|
| [正式逐局表](sim_v2_one_layer/results.csv) | 每个 `(map_id, event_seed)` 一行。含 `map_seed`、五个策略得分及 `success_*`、同局 `oracle` 和地图质量。A–D 共用 |
| [逐图质量表](sim_v2_one_layer/map_quality.csv) | 每图一行。`Q_mean`、`Q1_mean`、`Q_se`、`n_oracle`、`top_k`、`tier` 用于 B–D 的分组与核对 |
| [逐种子标定值](quality_analysis/q_seed_samples.csv) | `map_id, map_seed, q_seed, q3` 共 3,000 行。用于检查质量测量误差和分组稳定性 |
| [逐图策略表](sim_v2_one_layer/per_map_strategy.csv) · [逐图指标](sim_v2_one_layer/per_map_metrics.csv) | 每策略每图的均值、标准差、失败率及五策略池的条件方差指标。C 另提供[四策略池逐图表](section3_2_outputs/per_map_metrics_pool4.csv) |
| [仿真批次记录](sim_v2_one_layer/summary.json) | `design` 记录采集规模、种子起点和策略。旧版 `variance_components`、`ci95`、`cvar95` 分别使用 RE-ANOVA、逐局标准误和最差 5% 均值，报告的主估计见下文 |

地图质量主口径为 $Q_3(M)$。对每个标定事件取前 3 条可行通关路线的平均分，不足 3 条取实际条数，无通关路线记 0。20 个标定值的均值写入 `Q_mean`，样本标准差除以 $\sqrt{20}$ 得 `Q_se`。同批标定中单条最优值的均值为 `Q1_mean`，用于敏感性对照。逐局 `event_luck` 使用同局 Oracle 最优值减去 `Q1_mean`。

[仿真器分档](sim_v2_one_layer/run_experiment.py#L125)先将质量值去重，再取第 25、75 百分位数，边界分别归入两端。B、C 的[三档名单](quality_analysis/q_table.csv)为 39、79、32 张，另用七个等频档展示曲线。D 从每图一个质量值得到经验左四分位数，含边界并列图。本批两种算法的阴间图名单完全一致，换批次要重新核对。

## 三、各节的估计与发现

### §2 · A　收益波动从哪里来

采用固定均匀策略池的 **CRN-Orth**，校正共同随机数引起的策略间协方差。四项占比分母为四个估计分量之和。地图、策略、地图与策略交互、局内随机分别占 **28.6%、17.6%、19.6%、34.2%**。地图和局内随机合计为广义运气 **62.8%**，策略及交互合计为广义策略 **37.2%**。剔除固定后广义运气为 **81.0%**，说明该比例取决于候选策略池。RE-ANOVA 保留作对照。[分量表](variance_analysis/variance_components.csv) · [配对检验](variance_analysis/pairwise_crn_tests.csv)

### §3.1 · B　高质量地图会改变策略排名吗

用每图各策略的平均收益估计 $f_j(x)=E[R_{m,j,\cdot}\mid Q(M)=x]$，给出七档曲线和三档均分。对每一对策略，将逐图配对均分差对中心化地图质量回归。十对中低、高四分位组的差值均未变号，斜率检验最小的 Holm 校正 $p$ 值为 0.233。本批未能确认策略排序反转。[五策略池检验](quality_analysis/reversal_tests.csv) · [四策略池检验](quality_analysis/reversal_tests_pool4.csv) · [质量稳定性](quality_analysis/q_stability_raw.json)

### §3.2 · C　哪些地图更考验策略选择

逐图计算经有限重复与配对协方差修正的策略间方差 $V_S(m)$、平均事件方差 $V_U(m)$ 及 $\eta_S(m)=V_S(m)/(V_S(m)+V_U(m))$。先逐图相除，再在档内平均。按三档数据表保留四位小数，阴间图、普通图、天胡图的策略份额均值分别为 **0.5055、0.5948、0.3877**，四策略池为 **0.3457、0.3863、0.2029**。两池普通图点估计最高，倒 U 形的二次项经 Holm 校正后 $p$ 值为 0.054 和 0.057，形态证据有限。[三档结果](section3_2_outputs/conditional_variance_tiers.csv) · [曲线检验](section3_2_outputs/h_summary.json)

### §4 · D　均分、阴间图和最差一成

表 4-1 同列均值、标准差、5% 与 10% 左分位、最差 10% 均值、失败率、通关均分和阴间图均分。图 4-1(a) 画风险与收益，图 4-1(b) 画两组配对差。

- **面对同一批阴间图。** $\hat Q\le 10.15$，边界并列 4 张，共 39 张（26%）。CE-激进的总体均分 8.47、阴间图均分 7.23 均最高。仅重抽地图质量标定种子，原阴间图平均有 92.5% 留在该档。
- **面对各自的低分局。** 各策略分别取最差 300 局，边界并列只取补足 10% 的质量。CE-稳健的下尾均值点估计最高，为 2.41 分。固定的失败率为 16.87%，下尾均值为零。
- **解释均值差。** 令通关率为 $p_j$，通关均分为 $\mu_j^+$，则 $\mu_j=p_j\mu_j^+$。预先指定的 CE-稳健减 CE-均衡，总体均分差 −0.72 分，通关率项 +0.08、通关均分项 −0.80。另按 §2 追查 CE-稳健与贪心，前者通关率高 3.67 个百分点，下尾均值高 1.29 分（95% CI [−0.20, 2.66]），尚不能确定下尾优势。[两组差值与贡献](risk_analysis/pair_decomposition.csv) · [风险图表与复现](risk_analysis/README.md)

## 四、推断与复核

跨图推断以地图为独立抽样单位。同一地图内先对 20 个事件求配对均分差 $D_m^{ab}=T^{-1}\sum_t(R_{m,a,t}-R_{m,b,t})$。总体均值差使用自由度 149 的配对 $t$ 区间，固定的 39 张阴间图用自由度 38。需要重抽时用[共享推断函数](variance_analysis/shared_inference.py)的 **4,000 次整图 bootstrap、种子 20261208**。同图的所有事件和策略共用抽中次数。全组区间水平为 95%。五策略的十对比较和四策略的六对比较分别按相应检验族做 Holm 校正，§4 的风险区间为逐项区间。

D 在每次整图重抽后重估下四分位阈值及下尾均值。另一次敏感性分析固定地图与评估成绩，在每图内重抽标定种子，只考察分组变化。测试核对 A 的总体配对区间、B 的阴间图名单和均值区间，以及 D 的两项贡献之和。A 与 C 的分量对照使用同一策略池下的 $\overline{V_S}=\hat\sigma_S^2+\hat\sigma_{MS}^2$ 和 $\overline{V_U}=\hat\sigma_\varepsilon^2$。

复现现有图表可直接使用仓库中的正式数据，从各目录说明进入相应脚本。[A 的复现入口](variance_analysis/README.md) · [B 的复现入口](quality_analysis/README.md) · [C 的复现入口](section3_2_outputs/README.md) · [D 的复现入口](risk_analysis/README.md)

如需另采一批数据，从仓库根目录执行下列并行命令，另存到新目录。单层顺序入口使用不同的标定流程。

```powershell
python sim_v2_one_layer/run_parallel.py --maps 150 --events 20 --q-seeds 20 --offset 1000 --top-k 3 --workers 20 --out-dir sim_v2_one_layer/new_batch
```
