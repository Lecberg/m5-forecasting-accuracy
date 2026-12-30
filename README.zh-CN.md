# M5 Forecasting - Accuracy（Kaggle 沃尔玛零售分层销量预测）

[English](README.md) | 简体中文

本项目是 [Kaggle M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) 竞赛的端到端分层时间序列预测工程实现。任务目标是在未来 28 天内，对沃尔玛 3 个州、10 家门店、3,049 种商品共 **30,490 条底层商品-门店日销量序列**进行点预测，并在 **12 个聚合层级（总计 42,840 条时间序列）**上以官方 **WRMSSE**（加权均方根标度误差）指标进行统一评估。

## 核心亮点

- **精确且高效的官方 WRMSSE 评测器**：使用 `scipy.sparse` 构建 $42,840 \times 30,490$ 稀疏汇总矩阵，完整复现官方定义（12 层等权、末 28 天销售额加权、剔除商品上市前导零的缩放分母），单次全层级评测耗时仅 **22.5 ms**，并通过单元测试校验解析解与边界条件。
- **严格防数据泄露的滚动时间窗交叉验证**：设计 3 折滚动原点验证（涵盖同比同季节折 `yoy_season`、近期折 `recent_m1` 与官方验证窗 `public_val`），在所有滞后与滚动特征计算前强制屏蔽验证窗目标值，并以自动化测试验证逐日严格对齐。
- **低内存高性能特征与训练流水线**：基于 `Polars` + `Parquet` 与数值降精度、按门店拆分建模，在 32 GB 内存本地工作站上稳定处理约 5,900 万行面板数据，避免传统 `pandas` 全量展开导致的内存溢出。
- **4 周分期（Horizon-Bucketed）LightGBM 建模**：针对单模型 `lag >= 28` 导致的近期趋势缺失与体积负偏问题，按预测周次拆分为 4 个独立无递归预测桶（`shift = 7 / 14 / 21 / 28`），结合门店/部门级趋势动量、节假日前后效应与 SNAP 交互特征，在全部 3 个验证折及全部 12 个聚合层级上实现一致提升。

## 实验结果（3 折滚动交叉验证 WRMSSE，越低越好）

| 模型 / 方案 | 3 折均值 CV | `yoy_season` (`d_1549–1576`) | `recent_m1` (`d_1886–1913`) | `public_val` (`d_1914–1941`) |
|---|---:|---:|---:|---:|
| `naive_last_day`（末日朴素基线） | 1.44245 | 1.37707 | 1.48643 | 1.46386 |
| `seasonal_naive_28d`（28 天周期朴素基线） | 0.80734 | 0.77689 | 0.80740 | 0.83773 |
| `weekday_mean_4w`（近 4 周同星期均值） | 0.68386 | 0.64451 | 0.65465 | 0.75242 |
| `baseline_lgbm_v1`（按门店 10 模型，`lag >= 28`） | 0.56511 | 0.50620 | 0.54753 | 0.64160 |
| **`lgbm_v2_horizon4w`（10 门店 × 4 周分期共 40 模型，61 特征）** | **0.54949** | **0.49085** | **0.53617** | **0.62145** |

完整实验记录、12 个层级的逐层 WRMSSE 对比、偏差诊断与硬件环境配置请见 [EXECUTION_LOG.md](EXECUTION_LOG.md)。

## 项目结构

- `src/metrics.py` — 向量化稀疏矩阵精确 12 层 WRMSSE 评估器（约 22.5 ms/次）。
- `src/data.py` — `Polars` Parquet 缓存构建与按门店连续上市日面板加载器。
- `src/features.py` & `src/features_v2.py` — 严格无泄露特征工程流水线（`v1` 全期滞后基线与 `v2` 4 周分期滞后 `7/14/21/28` + 门店/部门级动量 + 节假日前后标识 + 价格相对特征）。
- `scripts/data_audit.py` — 数据完整性、零膨胀比例、未来价格覆盖率、节假日与销售额权重自动化审计脚本。
- `scripts/bench_stats.py` — 5 类统计学基线的 3 折 CV 基准评测脚本。
- `scripts/train_baseline_lgbm.py` & `scripts/train_lgbm_v2.py` — 支持断点续训的 CV 训练、全量 `d_1941` 重训与 Kaggle 提交文件自动化校验导出脚本。
- `tests/` — 单元测试套件（验证 WRMSSE 数学正确性、前导零剔除逻辑与零目标泄露约束）。
- `reports/` — 各阶段数据审计与模型评测的 JSON 报告。

## 快速复现

将 Kaggle 官方数据集 CSV 文件放入 `m5-forecasting-accuracy/` 目录后执行：

```bash
uv sync --python 3.12
uv run pytest -v
uv run python -m scripts.data_audit
uv run python -m scripts.bench_stats
uv run python -m scripts.train_lgbm_v2
```
