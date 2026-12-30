# M5 Forecasting - Accuracy (Kaggle)

English | [简体中文](README.zh-CN.md)

Hierarchical daily retail demand forecasting pipeline for the [Kaggle M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) competition (30,490 Walmart product-store series aggregated across 12 hierarchy levels / 42,840 series, evaluated by exact WRMSSE).

## Results (3-Fold Rolling-Origin CV WRMSSE)

| Model | Mean CV | `yoy_season` (`d_1549–1576`) | `recent_m1` (`d_1886–1913`) | `public_val` (`d_1914–1941`) |
|---|---:|---:|---:|---:|
| `naive_last_day` | 1.44245 | 1.37707 | 1.48643 | 1.46386 |
| `seasonal_naive_28d` | 0.80734 | 0.77689 | 0.80740 | 0.83773 |
| `weekday_mean_4w` | 0.68386 | 0.64451 | 0.65465 | 0.75242 |
| `baseline_lgbm_v1` (10 store models, lag >= 28) | 0.56511 | 0.50620 | 0.54753 | 0.64160 |
| **`lgbm_v2_horizon4w` (40 store x week models, 61 features)** | **0.54949** | **0.49085** | **0.53617** | **0.62145** |

See [EXECUTION_LOG.md](EXECUTION_LOG.md) for the complete experiment log, 12-level WRMSSE breakdown, hardware profile, and diagnostics.

## Project Structure

- `src/metrics.py` — Exact vectorized 12-level M5 WRMSSE scorer (`scipy.sparse`, ~22.5 ms/eval).
- `src/data.py` — Polars Parquet caching and contiguous post-release per-store panel loader.
- `src/features.py` & `src/features_v2.py` — Leak-free feature pipelines (baseline lag >= 28 and 4-week horizon-bucketed lags `7/14/21/28` with store/department trend ratios and event lead/lag indicators).
- `scripts/data_audit.py` — Automated dataset integrity, zero-inflation, event, and revenue-weight audit.
- `scripts/bench_stats.py` — Statistical baseline benchmarks across all CV folds.
- `scripts/train_baseline_lgbm.py` & `scripts/train_lgbm_v2.py` — Checkpointed CV training, final `d_1941` retraining, and audited Kaggle submission generation.
- `tests/` — Unit tests verifying exact WRMSSE calculation and zero target leakage.
- `reports/` — Saved JSON metrics and audit summaries.

## Reproducing

Place the Kaggle competition CSV files inside `m5-forecasting-accuracy/`, then run:

```bash
uv sync --python 3.12
uv run pytest -v
uv run python -m scripts.data_audit
uv run python -m scripts.bench_stats
uv run python -m scripts.train_lgbm_v2
```
