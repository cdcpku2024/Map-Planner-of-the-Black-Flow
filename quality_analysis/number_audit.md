# §3.1 数字审计

正文：`section_3_1.md`；复算时间：2026-12-11；检查项 109，通过 109。

| 检查项 | 正文值 | 复算值 | 来源 | 结果 |
|---|---:|---:|---|---|
| 地图数 N | 150 | 150 | `quality_summary.json` | PASS |
| Q3 均值 | 10.8598 | 10.8598 | `quality_summary.json` | PASS |
| Q3 标准差 | 1.0648 | 1.0648 | `quality_summary.json` | PASS |
| Q3 最小值 | 7.55 | 7.55 | `quality_summary.json` | PASS |
| Q3 最大值 | 13.6 | 13.6 | `quality_summary.json` | PASS |
| q_se 均值 | 0.154 | 0.154 | `quality_summary.json` | PASS |
| 可靠性 | 0.9764 | 0.9764 | `quality_summary.json` | PASS |
| 与样本内 Oracle 相关 | 0.9754 | 0.9754 | `quality_summary.json` | PASS |
| Q3 与 Q1 完全相同的图数 | 83 | 83 | `map_quality.csv` | PASS |
| Q3−Q1 平均差 | -0.0336 | -0.0336 | `map_quality.csv` | PASS |
| Q 稳定性整体同档率 | 0.7714 | 0.7714 | `q_stability.json` | PASS |
| Q 稳定性极阴间保持率 | 0.898 | 0.898 | `q_stability.json` | PASS |
| Q 稳定性极阴间区间下界 | 0.8182 | 0.8182 | `q_stability.json` | PASS |
| Q 稳定性极阴间区间上界 | 0.9545 | 0.9545 | `q_stability.json` | PASS |
| Q 稳定性极天胡保持率 | 0.9422 | 0.9422 | `q_stability.json` | PASS |
| Q 稳定性极天胡区间下界 | 0.8571 | 0.8571 | `q_stability.json` | PASS |
| Q 稳定性极天胡区间上界 | 1 | 1 | `q_stability.json` | PASS |
| Q 稳定性平均档位漂移 | 0.2339 | 0.2339 | `q_stability.json` | PASS |
| Q 稳定性跨两档比例 | 0.0052 | 0.0052 | `q_stability.json` | PASS |
| Q 稳定性随机基线 | 0.1429 | 0.1429 | `q_stability.json` | PASS |
| Q 稳定性非参数同档率 | 0.7791 | 0.7791 | `q_stability_raw.json` | PASS |
| Q 稳定性非参数极阴间 | 0.8988 | 0.8988 | `q_stability_raw.json` | PASS |
| Q 稳定性非参数极天胡 | 0.9466 | 0.9466 | `q_stability_raw.json` | PASS |
| 每档地图数下限 | 21 | 21 | `conditional_means.csv` | PASS |
| 每档地图数上限 | 22 | 22 | `conditional_means.csv` | PASS |
| 每策略每档局数下限 | 420 | 420 | `conditional_means.csv` | PASS |
| 每策略每档局数上限 | 440 | 440 | `conditional_means.csv` | PASS |
| oracle 极阴间 | 9.293 | 9.293 | `conditional_means.csv` | PASS |
| oracle 极天胡 | 12.619 | 12.619 | `conditional_means.csv` | PASS |
| oracle 两端差 | 3.326 | 3.326 | `conditional_means.csv` | PASS |
| ce_aggressive 极阴间 | 7.184 | 7.184 | `conditional_means.csv` | PASS |
| ce_aggressive 极天胡 | 9.264 | 9.264 | `conditional_means.csv` | PASS |
| ce_aggressive 两端差 | 2.08 | 2.08 | `conditional_means.csv` | PASS |
| greedy 极阴间 | 6.175 | 6.175 | `conditional_means.csv` | PASS |
| greedy 极天胡 | 8.919 | 8.919 | `conditional_means.csv` | PASS |
| greedy 两端差 | 2.744 | 2.744 | `conditional_means.csv` | PASS |
| ce_balanced 极阴间 | 6.541 | 6.541 | `conditional_means.csv` | PASS |
| ce_balanced 极天胡 | 8.836 | 8.836 | `conditional_means.csv` | PASS |
| ce_balanced 两端差 | 2.295 | 2.295 | `conditional_means.csv` | PASS |
| ce_conservative 极阴间 | 6.023 | 6.023 | `conditional_means.csv` | PASS |
| ce_conservative 极天胡 | 8.15 | 8.15 | `conditional_means.csv` | PASS |
| ce_conservative 两端差 | 2.127 | 2.127 | `conditional_means.csv` | PASS |
| fixed 极阴间 | 4.445 | 4.445 | `conditional_means.csv` | PASS |
| fixed 极天胡 | 5.898 | 5.898 | `conditional_means.csv` | PASS |
| fixed 两端差 | 1.453 | 1.453 | `conditional_means.csv` | PASS |
| 第 2 档 CE-均衡 | 7.634 | 7.634 | `conditional_means.csv` | PASS |
| 第 2 档 CE-激进 | 7.311 | 7.311 | `conditional_means.csv` | PASS |
| 反转检验对数 | 10 | 10 | `reversal_tests.csv` | PASS |
| 符号翻转对数 | 0 | 0 | `reversal_tests.csv` | PASS |
| Holm 最小 p | 0.2334 | 0.2334 | `reversal_tests.csv` | PASS |
| ce_conservative−fixed 斜率 | 0.399 | 0.399 | `reversal_tests.csv` | PASS |
| ce_conservative−fixed 原始 p | 0.0233 | 0.0233 | `reversal_tests.csv` | PASS |
| ce_aggressive−fixed 斜率 | 0.3926 | 0.3926 | `reversal_tests.csv` | PASS |
| ce_aggressive−fixed 原始 p | 0.0369 | 0.0369 | `reversal_tests.csv` | PASS |
| fixed−greedy 斜率 | -0.4226 | -0.4226 | `reversal_tests.csv` | PASS |
| fixed−greedy 原始 p | 0.034 | 0.034 | `reversal_tests.csv` | PASS |
| 非固定 6 对最大 |斜率| | 0.0683 | 0.0683 | `reversal_tests.csv` | PASS |
| 非固定 6 对最小原始 p | 0.6443 | 0.6443 | `reversal_tests.csv` | PASS |
| CE-稳健−固定 低档差 | 1.45 | 1.45 | `reversal_tests.csv` | PASS |
| CE-稳健−固定 高档差 | 2.9487 | 2.949 | `reversal_tests.csv` | PASS |
| fixed 单策略斜率 | 0.2858 | 0.2858 | `summary.json` | PASS |
| fixed 相关系数 r | 0.1378 | 0.1378 | `summary.json` | PASS |
| fixed 斜率 p | 0.0925 | 0.0925 | `summary.json` | PASS |
| CE 斜率下限 | 0.6401 | 0.6401 | `summary.json` | PASS |
| CE 斜率上限 | 0.6848 | 0.6848 | `summary.json` | PASS |
| 贪心斜率 | 0.7084 | 0.7084 | `summary.json` | PASS |
| Q1 ce_conservative−fixed 斜率 | 0.3911 | 0.3911 | `quality_out_v2_q1/reversal_tests.csv` | PASS |
| Q1 ce_aggressive−fixed 斜率 | 0.3778 | 0.3778 | `quality_out_v2_q1/reversal_tests.csv` | PASS |
| Q1 fixed−greedy 斜率 | -0.3972 | -0.3972 | `quality_out_v2_q1/reversal_tests.csv` | PASS |
| 4 池对数 | 6 | 6 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池斜率 1 | -0.0683 | -0.0683 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池斜率 2 | -0.0383 | -0.0383 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池斜率 3 | -0.0301 | -0.0301 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池斜率 4 | -0.0236 | -0.0236 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池斜率 5 | 0.0065 | 0.0065 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池斜率 6 | 0.0448 | 0.0448 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池最小原始 p | 0.6443 | 0.6443 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池 Holm 最大值 | 1 | 1 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 4 池符号翻转数 | 0 | 0 | `quality_out_v2_pool4/reversal_tests.csv` | PASS |
| 表 3-1 档0 ce_conservative 均值 | 6.26 | 6.264 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 ce_conservative 区间 | 0.35 | 0.354 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 ce_balanced 均值 | 7.01 | 7.013 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 ce_balanced 区间 | 0.47 | 0.472 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 ce_aggressive 均值 | 7.23 | 7.228 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 ce_aggressive 区间 | 0.6 | 0.599 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 fixed 均值 | 4.83 | 4.828 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 fixed 区间 | 0.56 | 0.56 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 greedy 均值 | 6.65 | 6.647 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档0 greedy 区间 | 0.5 | 0.5 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 ce_conservative 均值 | 7.42 | 7.418 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 ce_conservative 区间 | 0.45 | 0.449 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 ce_balanced 均值 | 8.22 | 8.225 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 ce_balanced 区间 | 0.43 | 0.435 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 ce_aggressive 均值 | 8.85 | 8.854 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 ce_aggressive 区间 | 0.4 | 0.403 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 fixed 均值 | 4.71 | 4.708 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 fixed 区间 | 0.5 | 0.503 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 greedy 均值 | 7.46 | 7.463 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档1 greedy 区间 | 0.43 | 0.433 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 ce_conservative 均值 | 8.16 | 8.161 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 ce_conservative 区间 | 0.77 | 0.767 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 ce_balanced 均值 | 8.62 | 8.622 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 ce_balanced 区间 | 0.87 | 0.874 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 ce_aggressive 均值 | 9.05 | 9.05 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 ce_aggressive 区间 | 0.93 | 0.933 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 fixed 均值 | 5.41 | 5.414 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 fixed 区间 | 0.94 | 0.936 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 greedy 均值 | 8.58 | 8.58 | `conditional_means_tiers.csv` | PASS |
| 表 3-1 档2 greedy 区间 | 0.88 | 0.88 | `conditional_means_tiers.csv` | PASS |
