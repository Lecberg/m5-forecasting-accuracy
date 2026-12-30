"""Fast flushed diagnostic pilot on CA_3 to tune speed + accuracy before full 10-store run."""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np

from src.features_v2 import CAT_COLS_V2, FEATURE_COLS_V2, WEEK_SHIFTS, build_bucket_frames, prepare_store_base_panel


def main() -> None:
    store_id = "CA_3"
    train_end = 1913
    train_start = train_end - 730 + 1

    t0 = time.perf_counter()
    panel = prepare_store_base_panel(store_id, train_start, train_end, train_end + 28)
    print(f"Base panel ready in {time.perf_counter() - t0:.2f}s ({panel.height:,} rows)", flush=True)

    # Check 4-week performance at 63 leaves, 450 trees, lr=0.05 (fast & strong)
    for num_leaves, n_est, lr in [(63, 450, 0.05), (95, 500, 0.05)]:
        params = {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "metric": "tweedie",
            "boosting_type": "gbdt",
            "learning_rate": lr,
            "num_leaves": num_leaves,
            "min_child_samples": 100,
            "subsample": 0.7,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "cat_smooth": 20.0,
            "max_bin": 255,
            "force_col_wise": True,
            "n_jobs": -1,
            "verbose": -1,
            "random_state": 42,
        }
        total_pred = 0.0
        total_true = 0.0
        sq_err = 0.0
        n_obs = 0
        t_run = time.perf_counter()
        for w_idx, shift in enumerate(WEEK_SHIFTS):
            tb = time.perf_counter()
            p_start = train_end + w_idx * 7 + 1
            p_end = train_end + (w_idx + 1) * 7
            tr, pr = build_bucket_frames(panel, shift, train_start, train_end, p_start, p_end)
            tf = time.perf_counter() - tb

            model = lgb.LGBMRegressor(**params, n_estimators=n_est)
            model.fit(tr[FEATURE_COLS_V2], tr["sales"].to_numpy(dtype=np.float32), categorical_feature=CAT_COLS_V2)
            pred = np.clip(model.predict(pr[FEATURE_COLS_V2]), 0.0, None)
            true = pr["sales"].to_numpy(dtype=np.float32)

            rmse = float(np.sqrt(np.mean((true - pred) ** 2)))
            bias = float((pred.sum() / true.sum() - 1.0) * 100.0)
            total_pred += float(pred.sum())
            total_true += float(true.sum())
            sq_err += float(np.sum((true - pred) ** 2))
            n_obs += len(true)
            print(
                f"  leaves={num_leaves:3d} n_est={n_est} W{w_idx+1}(s={shift:2d}): "
                f"rmse={rmse:.4f} bias={bias:+.2f}% feat={tf:.1f}s total={time.perf_counter()-tb:.1f}s",
                flush=True,
            )
        overall_rmse = float(np.sqrt(sq_err / n_obs))
        overall_bias = (total_pred / total_true - 1.0) * 100.0
        print(
            f"--> CA_3 (leaves={num_leaves}, n_est={n_est}): "
            f"rmse={overall_rmse:.4f}, bias={overall_bias:+.2f}%, time={time.perf_counter() - t_run:.1f}s\n",
            flush=True,
        )


if __name__ == "__main__":
    main()
