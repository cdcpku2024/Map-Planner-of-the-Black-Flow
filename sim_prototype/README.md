# 黑流树海（v1.4）仿真与 M4 策略实验原型

本目录包含《沉沦者的黑流树海》路线规划项目的可运行 Python 仿真原型、一层出口影子价格回归器、7 种策略对比测试及可视化脚本。

## 1. 环境要求

- Python 3.10+
- 第三方依赖：`numpy`、`scipy`、`matplotlib`

```bash
pip install numpy scipy matplotlib
```

## 2. 目录结构

| 文件 | 职责说明 |
|---|---|
| `config.py` | 第 11 节全部可调参数（网格尺寸、有效节点数、AP、难度区间、商店与事件概率等） |
| `env.py` | 确定化 CRN 地图生成器（`generate_map_instance`）、战斗/事件/商店/零件状态转移 |
| `shadow_price.py` | 一层出口资源影子价格 OLS 多元线性回归模块（独立训练集拟合 $\beta_j$、标准误、$t/p$ 值与 $R^2$） |
| `policies.py` | 后验 `Oracle`、3 种静态 `CE`、主推升级 `M4 (ce_adaptive)`、`Fixed`、`Greedy` |
| `run_experiment.py` | 200 局快速对比仿真 + 配对 $t$ 检验 + 生成 `fig1`～`fig3` |
| `run_large_experiment.py` | **21,000 局（600 地图 $\times$ 5 次事件重抽样 $\times$ 7 策略）多进程并行仿真 + 四大专题分析 + 生成 `theme1`～`theme4`** |
| `results.csv` / `large_results.csv` | 200 局单次测试表 / 3,000 实例（21,000 局）双层随机明细表 |
| `map_level_summary.csv` | 600 张独立地图的先天质量 $Q$ 与各策略 5 次均值汇总表 |
| `summary.json` / `themes_summary.json` | 200 局统计摘要 / 21,000 局四大专题完整 JSON 指标 |
| `shadow_price_model.json` | 一层出口影子价格回归模型的原始 OLS 系数与稳健有效权重 |
| `fig1`～`fig3_*.png` | 200 局欧非值回归、三档分层与效用/影子价格图 |
| `theme1`～`theme4_*.png` | 21,000 局四大专题图（正交方差分解、质量收益反转、策略重要性、CLT 逆转衰减） |

## 3. 一键复现命令

无论在仓库根目录还是进入 `sim_prototype/` 目录，均可直接安装依赖并运行：

```bash
git clone https://github.com/cdcpku2024/Map-Planner-of-the-Black-Flow.git
cd Map-Planner-of-the-Black-Flow
pip install -r sim_prototype/requirements.txt

# 从仓库根目录直接运行（或在 sim_prototype/ 下运行）
python sim_prototype/run_experiment.py        # 200 局快速实验 (~30s)
python sim_prototype/run_large_experiment.py  # 21,000 局多进程大规模实验与四大专题分析 (~37s)
```
