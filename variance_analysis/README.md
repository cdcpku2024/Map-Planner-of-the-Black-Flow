# 方差分解与全组共享统计推断（variance_analysis）

本目录对应报告 **§2（#1 方差分解 + 统计推断）**，并提供供 B、C、D 复用的共享统计推断工具包 [shared_inference.py](shared_inference.py)。

## 1. 文件清单

| 文件 | 内容 |
|---|---|
| `shared_inference.py` | 全组共享推断函数：平衡面板读取、整图聚类 Bootstrap、CRN 配对 $t$ 检验、方差缩减率、Holm / BH 校正 |
| `variance_analysis.py` | §2 主分析脚本：计算 `CRN-Orth` 与 `RE-ANOVA` 方差分量、4,000 次聚类 Bootstrap 95% CI、10 对 CRN 配对检验与作图 |
| `variance_components.csv` | 5 策略池与 4 自适应策略池（剔除固定路线）在两套口径下的完整分量与 95% CI |
| `pairwise_crn_tests.csv` | 10 对策略地图级 CRN 配对检验（均差、配对/非配对 SE、方差缩减率 VR、Holm/BH 校正 $p$ 值） |
| `variance_summary.json` | §2 全部数值指标汇总（JSON） |
| `table_variance.md` | 表 2-1 成稿 |
| `fig_2_1_variance_crn.png` | 图 2-1 双联主图：(a) CRN-Orth 方差占比与 95% CI；(b) 10 对策略 CRN 配对检验森林图 |
| `section_2.md` | 报告 §2 正式正文稿（1 图 1 表） |
| `section_2_傻瓜式数学推导讲解.md` | 零代码、逐步手推的数学原理与推导讲义 |

## 2. 一键复现

在仓库根目录执行（仅依赖 `numpy`、`scipy`、`matplotlib`，不调用模拟器）：

```bash
python variance_analysis/shared_inference.py
python variance_analysis/variance_analysis.py --results sim_v2_one_layer/results.csv --out-dir variance_analysis
```

## 3. 给 C、D 的共享工具调用示例

```python
from variance_analysis.shared_inference import (
    load_balanced_results,
    map_cluster_bootstrap,
    paired_map_test,
    holm_adjust,
)

map_ids, strats, Y = load_balanced_results(
    "sim_v2_one_layer/results.csv",
    strategy_cols=["ce_conservative", "ce_balanced", "ce_aggressive", "fixed", "greedy"],
)
# 例 1：对任意整图统计量做 4,000 次地图聚类 Bootstrap（种子与 §3.1 统一为 20261208）
boot = map_cluster_bootstrap(Y, lambda y_sub: {"mean_agg": float(y_sub[:, :, 2].mean())})

# 例 2：地图级 CRN 配对检验与方差缩减率
res = paired_map_test(Y[:, :, 0], Y[:, :, 4])  # ce_conservative vs greedy
```
