# M5 Forecasting - Accuracy: Execution Log

> Project workspace: `C:\Users\Mth13\Desktop\M5_Competition_Kaggle`  
> Last updated: 2026-12-30

---

## 1. Environment & Hardware Profile

- **OS:** Windows (PowerShell 5.1)
- **CPU:** Intel Core Ultra 7 255HX (20 cores / 20 threads)
- **RAM:** 31.36 GB total (~19.24 GB free at start)
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, driver 621.47)
- **Python Environment:** `uv 0.10.12` + CPython `3.12.11` (`.venv/`)
  - Core libraries: `lightgbm==4.7.0`, `polars==2.2.0`, `pyarrow==27.0.0`, `numpy==2.6.0`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `pytest==9.2.0`
  - Config files: `pyproject.toml`, `.gitignore`

---

## 2. Validation Scheme & Exact Metric

- **Metric:** Exact official M5 **WRMSSE** across all 12 aggregation levels (42,840 series total), implemented with a sparse rollup matrix in `src/metrics.py` (`22.5 ms` per evaluation).
  - Equal weight ($1/12$) per hierarchy level; within each level, weighted by cumulative dollar sales over the last 28 days of the training window.
  - Scale denominator computed from each series' first non-zero sales day onward (leading zeros excluded).
- **Rolling-Origin CV Folds** (`src/config.py`):
  1. `yoy_season`: train $\le$ `d_1548`, validate `d_1549`–`d_1576` (late May–June 2015, matching the calendar season of the final `d_1942`–`d_1969` test window).
  2. `recent_m1`: train $\le$ `d_1885`, validate `d_1886`–`d_1913`.
  3. `public_val`: train $\le$ `d_1913`, validate `d_1914`–`d_1941` (exact original competition validation window).
- **Leakage Controls:**
  - All sales strictly after `train_end_day` are masked to `null` before computing any lag or rolling feature.
  - Post-release calendar days are kept contiguous (`wm_yr_wk >= release_wk`) with forward-filled prices so row shifts equal exact calendar-day shifts.
  - Verified by 7 automated unit tests (`tests/test_metrics.py`, `tests/test_features.py`, `tests/test_features_v2.py`).

---

## 3. Scoreboard Summary (WRMSSE — Lower Is Better)

| Run / Model | Mean 3-Fold CV | `yoy_season` (`d_1549–1576`) | `recent_m1` (`d_1886–1913`) | `public_val` (`d_1914–1941`) | Runtime | Submission File |
|---|---:|---:|---:|---:|---:|---|
| All-zeros sanity check | — | — | — | 5.44646 | 22.5 ms | — |
| `naive_last_day` | 1.44245 | 1.37707 | 1.48643 | 1.46386 | 5.3 s* | — |
| `mean_28d` | 1.03945 | 0.93860 | 1.09748 | 1.08227 | 5.3 s* | — |
| `seasonal_naive_7d` | 0.85170 | 0.76263 | 0.92278 | 0.86970 | 5.3 s* | — |
| `seasonal_naive_28d` | 0.80734 | 0.77689 | 0.80740 | 0.83773 | 5.3 s* | — |
| `weekday_mean_4w` | 0.68386 | 0.64451 | 0.65465 | 0.75242 | 5.3 s* | — |
| **`baseline_lgbm_v1`** (10 store models, lag $\ge$ 28) | **0.56511** | **0.50620** | **0.54753** | **0.64160** | 11m 23s | `submissions/baseline_lgbm_v1.csv` |
| **`lgbm_v2_horizon4w`** (40 store×week models, 61 feats) | **0.54949** | **0.49085** | **0.53617** | **0.62145** | 45m 39s | `submissions/lgbm_v2_horizon4w.csv` |

*\*All 5 statistical baselines ran together in 5.29 seconds.*

---

## 4. Detailed Execution History

### Step 1 — Environment Setup & Exact WRMSSE Scorer
- **Commands:**
  ```powershell
  uv sync --python 3.12
  uv run pytest -v
  ```
- **Code Created:** `pyproject.toml`, `.gitignore`, `src/config.py`, `src/metrics.py`, `src/data.py`, `tests/test_metrics.py`.
- **Result:** All 4 WRMSSE tests passed in `1.74s` (exact zero on perfect predictions, leading-zero exclusion in scale, $1/12$ level weight sum, analytical score verification).

### Step 2 — Automated Data Audit & Parquet Caching
- **Command:**
  ```powershell
  uv run python -m scripts.data_audit
  ```
- **Duration:** `3.37s`
- **Artifacts:** `data_cache/{calendar,sell_prices,sales_eval}.parquet`, `reports/data_audit.json`
- **Key Findings:**
  - Dataset integrity verified: `30,490` bottom series, `42,840` hierarchy series, `6,841,121` price rows, `60,980` submission rows (`30,490` validation + `30,490` evaluation).
  - Future evaluation price coverage (`d_1942`–`d_1969`, weeks `11617`–`11621`): `152,450 / 152,450` store-item-week pairs present (**0 missing**).
  - Post-launch zero-inflation & revenue weights (last 28 days through `d_1941`):
    - `FOODS`: `52.18%` zeros, `57.30%` of revenue weight (`14,370` series)
    - `HOUSEHOLD`: `64.10%` zeros, `29.80%` of revenue weight (`10,470` series)
    - `HOBBIES`: `72.24%` zeros, `12.90%` of revenue weight (`5,650` series)
  - State revenue shares: `CA` `44.14%`, `WI` `28.27%`, `TX` `27.60%`.
  - Lowest 5 sales days in history are all 5 Christmases (`11`–`20` total units vs ~`18,000`–`55,000` on normal days).
  - Events in final test window (`d_1942`–`d_1969`): `MemorialDay` (`d_1949`), `NBAFinalsStart` (`d_1952`), `Ramadan starts` (`d_1957`), `NBAFinalsEnd` + `Father's day` (`d_1969`).
  - All-zeros sanity check on `public_val`: WRMSSE = `5.44646` (computed in `22.5 ms`).

### Step 3 — Statistical Baselines Benchmark
- **Command:**
  ```powershell
  uv run python -m scripts.bench_stats
  ```
- **Duration:** `5.29s`
- **Artifacts:** `reports/stat_baselines.json`
- **Result:** Best statistical benchmark was `weekday_mean_4w` (mean of last 4 occurrences of each weekday) at **`0.68386`** mean CV WRMSSE (`yoy_season`: `0.64451`, `recent_m1`: `0.65465`, `public_val`: `0.75242`).

### Step 4 — Fast Baseline LightGBM (`baseline_lgbm_v1`)
- **Commands:**
  ```powershell
  uv run pytest -v
  uv run python -m scripts.train_baseline_lgbm
  ```
- **Duration:** `11m 23s` (`679.0s` training + export; 5 pytest tests passed in `0.75s`)
- **Architecture (`src/features.py`, `scripts/train_baseline_lgbm.py`):**
  - 10 independent per-store LightGBM regressors (`objective="tweedie"`, `tweedie_variance_power=1.1`, `num_leaves=63`, `learning_rate=0.05`, `min_child_samples=50`, `subsample=0.7`, `colsample_bytree=0.7`).
  - 730-day training window (2 years), 39 non-recursive horizon-safe features (lags `28, 35, 42, 49, 56, 364`, rolling stats shifted by 28, price ratios/momentum, calendar/SNAP/events).
  - Early stopping on last 28 days of training window + refit through `train_end_day`; final retrain through `d_1941` used median store iterations from CV (`CA_1: 362, CA_2: 153, CA_3: 190, CA_4: 153, TX_1: 187, TX_2: 207, TX_3: 100, WI_1: 163, WI_2: 326, WI_3: 196`).
- **Artifacts:**
  - `submissions/baseline_lgbm_v1.csv`
  - `reports/baseline_lgbm_v1.json`
  - `models/baseline_v1_{public_val,eval}_preds.npy`
- **Results:**
  - Mean 3-Fold CV WRMSSE: **`0.56511`** (`-0.11875` vs `weekday_mean_4w`).
  - Per-fold scores & volume bias:
    - `yoy_season`: `0.50620` (`L01_Total=0.26292`, `L12=0.80880`, bias `-2.13%`)
    - `recent_m1`: `0.54753` (`L01_Total=0.31177`, `L12=0.83680`, bias `-1.04%`)
    - `public_val`: `0.64160` (`L01_Total=0.51774`, `L12=0.84236`, bias `-5.78%`)
  - Submission audit: `60,980 × 29`, `0` NaNs, min `0.00202`, max `177.68561`, predicted daily total `43,212.0` vs prior 28-day actual `43,991.6` (ratio `0.9823`).
- **Diagnostic Takeaway:** Restricting all lags to $\ge 28$ days blinded the model to recent 1–27 day momentum, causing a `-5.78%` volume under-prediction on `public_val`.

### Step 5 — Single-Store Pilot (`CA_3`) for 4-Week Horizon Architecture
- **Commands:**
  ```powershell
  uv run pytest -v
  uv run python -m scripts.pilot_v2
  ```
- **Duration:** `3m 04s` (7 pytest tests passed in `1.32s`)
- **Note:** An initial 3-year / 127-leaf / 800-tree pilot (`task-72`) was cancelled after 5 minutes due to excessive runtime and buffered stdout; switched to flushed 730-day pilot comparing `leaves=63, n_est=450` vs `leaves=95, n_est=500`.
- **Pilot Results on `CA_3` (`public_val`):**
  - `leaves=63, n_est=450`: RMSE `2.5993`, bias `+1.06%`, time `82.1s` (winner on both accuracy and speed; W1 RMSE `2.5177` vs W4 RMSE `2.7121`).
  - `leaves=95, n_est=500`: RMSE `2.6163`, bias `+0.90%`, time `99.6s`.

### Step 6 — 4-Week Horizon-Bucketed LightGBM (`lgbm_v2_horizon4w`)
- **Command:**
  ```powershell
  uv run python -m scripts.train_lgbm_v2
  ```
- **Duration:** `45m 39s` (`2737.0s` total across 3 CV folds + final retrain = 160 LightGBM models)
- **Architecture (`src/features_v2.py`, `scripts/train_lgbm_v2.py`):**
  - 10 stores × 4 weekly horizon buckets (`W1: shift=7`, `W2: shift=14`, `W3: shift=21`, `W4: shift=28`) = 40 models per fold.
  - 61 features: horizon-safe item lags (`S, S+1, S+2, S+3, S+7, S+14, S+21, S+28, 364`), multi-scale rolling stats (`7/14/28/60/180`), trend ratios (`trend_7_28`, `trend_28_180`, `diff_7_28`), 4-week and 8-week same-weekday averages, `days_since_sale`, store & department aggregate rolling means/trends, `next_event_type_1` / `prev_event_type_1`, `snap_x_foods`, and relative department price.
  - Hyperparameters: `objective="tweedie"`, `tweedie_variance_power=1.1`, `metric="tweedie"`, `learning_rate=0.06`, `n_estimators=360`, `num_leaves=63`, `min_child_samples=100`, `subsample=0.7`, `colsample_bytree=0.6`, `reg_alpha=0.5`, `reg_lambda=2.0`, `cat_smooth=20.0`, `max_bin=127`, `force_col_wise=True`.
- **Artifacts:**
  - `submissions/lgbm_v2_horizon4w.csv`
  - `reports/lgbm_v2_horizon4w.json`
  - `models/lgbm_v2_{yoy_season,recent_m1,public_val,eval}_preds.npy`
- **Results (`v2` vs `v1`):**
  - Mean 3-Fold CV WRMSSE: **`0.54949`** (`-0.01562` vs `v1`).
  - `yoy_season`: **`0.49085`** (`-0.01535`; `L01_Total=0.24311`, `L12=0.79496`, bias `-2.52%`)
  - `recent_m1`: **`0.53617`** (`-0.01136`; `L01_Total=0.26443`, `L12=0.82827`, bias `-0.68%`)
  - `public_val`: **`0.62145`** (`-0.02015`; `L01_Total=0.48814`, `L12=0.83019`, bias `-5.25%`; weekly bias: `W1 -2.57%`, `W2 -2.82%`, `W3 -8.12%`, `W4 -7.21%`)
  - Submission audit: `60,980 × 29`, `0` NaNs, min `0.00261`, max `173.82237`, predicted daily total `44,453.9` vs prior 28-day actual `43,991.6` (ratio `1.0105`).

#### Per-Level WRMSSE Comparison on `public_val` (`d_1914`–`d_1941`)
| Level | `weekday_mean_4w` | `baseline_lgbm_v1` | `lgbm_v2_horizon4w` | `v2` vs `v1` |
|---|---:|---:|---:|---:|
| `L01_Total` | 0.60561 | 0.51774 | 0.48814 | -0.02960 |
| `L02_State` | 0.64686 | 0.52411 | 0.50200 | -0.02211 |
| `L03_Store` | 0.69878 | 0.57374 | 0.56975 | -0.00399 |
| `L04_Category` | 0.64273 | 0.53254 | 0.49530 | -0.03724 |
| `L05_Department` | 0.72484 | 0.57607 | 0.54195 | -0.03412 |
| `L06_State_Category` | 0.68639 | 0.55367 | 0.52911 | -0.02456 |
| `L07_State_Department` | 0.75401 | 0.59656 | 0.57699 | -0.01957 |
| `L08_Store_Category` | 0.73778 | 0.61514 | 0.60665 | -0.00849 |
| `L09_Store_Department` | 0.79911 | 0.66832 | 0.66769 | -0.00063 |
| `L10_Item` | 0.90296 | 0.85182 | 0.82290 | -0.02892 |
| `L11_State_Item` | 0.91120 | 0.84715 | 0.82668 | -0.02047 |
| `L12_Store_Item` | 0.91880 | 0.84236 | 0.83019 | -0.01217 |
| **Overall** | **0.75242** | **0.64160** | **0.62145** | **-0.02015** |

---

## 5. Next Planned Iteration

- **Direct Aggregate Forecaster + Top-Down Reconciliation:** Train trend-aware models directly on the 30 `Store × Category` (or 70 `Store × Department`) daily series and reconcile `models/lgbm_v2_*_preds.npy` top-down to eliminate the remaining `-0.68%` to `-5.25%` negative volume bias at Levels 1–8.
- **Model Diversity (Phase 5):** Add GPU-accelerated CatBoost / XGBoost (`reg:tweedie`) on the RTX 5070 and recursive LightGBM, then blend out-of-fold predictions across all 3 CV folds.
