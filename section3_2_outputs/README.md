# §3.2 条件方差与策略重要性：新增输出

本目录集中存放 §3.2 的新增脚本、表格与图，避免与仓库原有的 `quality_analysis/` 文件混放。报告正文仍在 `final_report/`：

- `final_report/section_3_2_report_detailed.md`
- `final_report/section_3_2_report.md`
- `final_report/section_3_2_compact.md`

## 文件分组

### 脚本

- `recompute_pool4.py`：重算 4 策略池的每图指标。
- `h_curve_analysis.py`：七档 \(h(x)\)、模型比较与 Holm 校正。
- `event_bootstrap_h.py`：局内事件层 bootstrap。
- `q_error_h.py`：Q 测量误差传播，并对比三层区间宽度。
- `section_3_2_tables.py`：生成三档表 3-2a/3-2b 与七档面板数据。
- `plot_section3_final.py`：生成图 3-1(c) 与三联预览图。

### 数据与表

- `per_map_metrics_pool4.csv`：4 策略池每图指标。
- `conditional_variance_tiers.csv`：三档 \(V_S,V_U,\eta_S,\Delta_{\max}\)。
- `conditional_variance_bins_final.csv`：七档面板数据。
- `h_curve_bins.csv`、`h_model_comparison.csv`、`h_model_coefficients.csv`、`h_summary.json`：七档与模型比较。
- `event_bootstrap_bins.csv`、`event_bootstrap_maps.csv`、`event_bootstrap_models.csv`、`event_bootstrap_summary.json`：事件层 bootstrap。
- `q_error_bins.csv`、`q_error_maps.csv`、`q_error_models.csv`、`q_error_summary.json`：Q 误差传播。
- `section_3_2_numbers.json`、`table_3_2.md`：最终数字与表 3-2。

### 图

- `fig_h_curve_5v4.png`：5 池/4 池七档 \(h(x)\) 与地图层区间。
- `fig_event_bootstrap_h.png`：事件层 bootstrap。
- `fig_q_error_h.png`：Q 误差传播；下排为地图层、事件层、Q 误差三层区间宽度对比。
- `fig_3_1c_variance.png`：报告图 3-1(c) 单图。
- `quality_curves3_final.png`：图 3-1 三联预览。

## 复现命令

在仓库根目录运行：

```bash
python section3_2_outputs/recompute_pool4.py
python section3_2_outputs/h_curve_analysis.py
python section3_2_outputs/event_bootstrap_h.py
python section3_2_outputs/q_error_h.py
python section3_2_outputs/section_3_2_tables.py
python section3_2_outputs/plot_section3_final.py
```

脚本仍从 `quality_analysis/q_table.csv`、`quality_analysis/q_seed_samples.csv` 与 `sim_v2_one_layer/` 读取原始输入；所有新输出写入本目录。
