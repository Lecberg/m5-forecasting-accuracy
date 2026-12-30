from __future__ import annotations

import json
import time

import numpy as np

from src.config import CV_FOLDS, HORIZON, REPORTS_DIR
from src.data import load_calendar_and_prices_pd, load_wide_sales_and_meta
from src.metrics import WRMSSEEvaluator, compute_last_28d_dollar_sales


def predict_baselines(train_sales: np.ndarray, horizon: int = HORIZON) -> dict[str, np.ndarray]:
    n_series = train_sales.shape[0]
    last_28 = train_sales[:, -28:]
    last_7 = train_sales[:, -7:]

    # Average of the last 4 occurrences of each weekday, tiled across 4 weeks
    # last_28 reshaped to (n_series, 4, 7) -> mean over axis=1 -> (n_series, 7) -> tile x4
    wk_mean = last_28.reshape(n_series, 4, 7).mean(axis=1)
    weekday_mean_4w = np.tile(wk_mean, (1, 4))

    return {
        "naive_last_day": np.repeat(train_sales[:, -1:], horizon, axis=1),
        "seasonal_naive_7d": np.tile(last_7, (1, 4)),
        "seasonal_naive_28d": last_28.copy(),
        "mean_28d": np.repeat(last_28.mean(axis=1, keepdims=True), horizon, axis=1),
        "weekday_mean_4w": weekday_mean_4w,
    }


def main() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_df, sales_mat = load_wide_sales_and_meta()
    cal_pd, prices_pd = load_calendar_and_prices_pd()

    # Build wide DataFrame view for dollar sales computation
    import pandas as pd

    day_cols = [f"d_{d}" for d in range(1, sales_mat.shape[1] + 1)]
    sales_df = pd.concat([meta_df[["store_id", "item_id"]], pd.DataFrame(sales_mat, columns=day_cols)], axis=1)

    results: dict[str, dict] = {}
    for fold_name, train_end in CV_FOLDS:
        train_sales = sales_mat[:, :train_end]
        y_true = sales_mat[:, train_end : train_end + HORIZON]
        dollars = compute_last_28d_dollar_sales(sales_df, cal_pd, prices_pd, train_end_day=train_end)

        ev = WRMSSEEvaluator(
            meta_df=meta_df[["item_id", "dept_id", "cat_id", "store_id", "state_id"]],
            train_sales=train_sales,
            last_28d_dollar_sales=dollars,
            horizon=HORIZON,
        )

        preds = predict_baselines(train_sales, horizon=HORIZON)
        fold_res = {}
        for name, y_pred in preds.items():
            bd = ev.score(y_true, y_pred)
            fold_res[name] = {
                "overall": round(bd.overall, 5),
                "by_level": {k: round(v, 5) for k, v in bd.by_level.items()},
            }
        results[fold_name] = fold_res

    # Summary table across folds
    summary = {}
    model_names = list(results[CV_FOLDS[0][0]].keys())
    for m in model_names:
        scores = [results[f][m]["overall"] for f, _ in CV_FOLDS]
        summary[m] = {
            "mean_cv": round(float(np.mean(scores)), 5),
            **{f: results[f][m]["overall"] for f, _ in CV_FOLDS},
        }

    out = {"summary": summary, "detailed": results, "runtime_seconds": round(time.perf_counter() - t0, 2)}
    (REPORTS_DIR / "stat_baselines.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Statistical Baselines (WRMSSE) ===")
    for m, vals in sorted(summary.items(), key=lambda kv: kv[1]["mean_cv"]):
        print(
            f"{m:20s} | mean_cv={vals['mean_cv']:.5f} | "
            f"yoy={vals['yoy_season']:.5f} | recent_m1={vals['recent_m1']:.5f} | public_val={vals['public_val']:.5f}"
        )
    print(f"Done in {out['runtime_seconds']}s")


if __name__ == "__main__":
    main()
