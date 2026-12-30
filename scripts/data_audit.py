from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import polars as pl

from src.config import CACHE_DIR, DATA_DIR, EVAL_END_DAY, REPORTS_DIR, VAL_END_DAY
from src.data import ensure_parquet_cache
from src.metrics import WRMSSEEvaluator, compute_last_28d_dollar_sales


def main() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_parquet_cache()

    cal = pl.read_parquet(CACHE_DIR / "calendar.parquet")
    prices = pl.read_parquet(CACHE_DIR / "sell_prices.parquet")
    sales = pl.read_parquet(CACHE_DIR / "sales_eval.parquet")

    day_cols_all = [f"d_{d}" for d in range(1, EVAL_END_DAY + 1)]
    sales_mat = sales.select(day_cols_all).to_numpy()  # (30490, 1941)

    # 1. Basic dimensions & integrity
    val_csv = pl.read_csv(DATA_DIR / "sales_train_validation.csv", n_rows=5)
    sub_csv = pl.read_csv(DATA_DIR / "sample_submission.csv")
    n_val_rows = sub_csv.filter(pl.col("id").str.ends_with("_validation")).height
    n_eval_rows = sub_csv.filter(pl.col("id").str.ends_with("_evaluation")).height

    # 2. Zero-inflation & active life analysis
    nonzero = sales_mat > 0
    first_nz = np.argmax(nonzero, axis=1)
    active_days = EVAL_END_DAY - first_nz
    active_zeros = np.array([(sales_mat[i, first_nz[i] :] == 0).mean() for i in range(len(sales_mat))])

    cat_arr = sales["cat_id"].to_numpy()
    zero_by_cat = {
        cat: {
            "series": int((cat_arr == cat).sum()),
            "overall_zero_rate": round(float((sales_mat[cat_arr == cat] == 0).mean()), 4),
            "post_launch_zero_rate": round(float(active_zeros[cat_arr == cat].mean()), 4),
            "mean_daily_sales_last_365d": round(float(sales_mat[cat_arr == cat, -365:].mean()), 4),
        }
        for cat in sorted(np.unique(cat_arr))
    }

    # 3. Check Christmas zero-sales anomalies & max daily total
    daily_totals = sales_mat.sum(axis=0)
    low_days_idx = np.argsort(daily_totals)[:6]
    cal_pd = cal.to_pandas()
    lowest_days = [
        {
            "d": f"d_{idx + 1}",
            "date": str(cal_pd.loc[cal_pd["day_num"] == idx + 1, "date"].iloc[0].date()),
            "total_units": int(daily_totals[idx]),
            "event_1": str(cal_pd.loc[cal_pd["day_num"] == idx + 1, "event_name_1"].iloc[0]),
        }
        for idx in low_days_idx
    ]

    # 4. Check future evaluation window (d_1942..d_1969) events & price coverage
    future_cal = cal.filter((pl.col("day_num") >= 1942) & (pl.col("day_num") <= 1969))
    future_events = (
        future_cal.filter(pl.col("event_name_1").is_not_null())
        .select(["day_num", "date", "event_name_1", "event_type_1", "event_name_2"])
        .to_dicts()
    )
    for row in future_events:
        row["date"] = str(row["date"])

    future_weeks = future_cal["wm_yr_wk"].unique().to_list()
    future_price_pairs = (
        prices.filter(pl.col("wm_yr_wk").is_in(future_weeks))
        .select(["store_id", "item_id", "wm_yr_wk"])
        .height
    )
    expected_future_pairs = 30490 * len(future_weeks)

    # 5. WRMSSE weight distribution at public_val (train_end=1913) and final eval (train_end=1941)
    sales_pd = sales.to_pandas()
    prices_pd = prices.to_pandas()
    dollars_1913 = compute_last_28d_dollar_sales(sales_pd, cal_pd, prices_pd, train_end_day=VAL_END_DAY)
    dollars_1941 = compute_last_28d_dollar_sales(sales_pd, cal_pd, prices_pd, train_end_day=EVAL_END_DAY)

    ev = WRMSSEEvaluator(
        meta_df=sales_pd[["item_id", "dept_id", "cat_id", "store_id", "state_id"]],
        train_sales=sales_mat[:, :VAL_END_DAY],
        last_28d_dollar_sales=dollars_1913,
    )
    # Time one score call
    t_s = time.perf_counter()
    zero_score = ev.score(sales_mat[:, VAL_END_DAY:EVAL_END_DAY], np.zeros((30490, 28), dtype=np.float32))
    score_ms = (time.perf_counter() - t_s) * 1000.0

    # Revenue share by state & category (last 28 days of d_1941)
    sales_pd["rev_1941"] = dollars_1941
    rev_by_state = (sales_pd.groupby("state_id")["rev_1941"].sum() / dollars_1941.sum()).round(4).to_dict()
    rev_by_cat = (sales_pd.groupby("cat_id")["rev_1941"].sum() / dollars_1941.sum()).round(4).to_dict()
    zero_rev_series_1913 = int((dollars_1913 == 0).sum())
    zero_rev_series_1941 = int((dollars_1941 == 0).sum())

    summary = {
        "n_bottom_series": int(sales.height),
        "n_total_hierarchy_series": int(ev.n_total),
        "submission_rows": {"total": sub_csv.height, "validation": n_val_rows, "evaluation": n_eval_rows},
        "validation_csv_sample_cols": len(val_csv.columns),
        "sell_prices_rows": int(prices.height),
        "future_price_coverage": {
            "weeks": future_weeks,
            "present_pairs": int(future_price_pairs),
            "expected_pairs": int(expected_future_pairs),
            "missing_pairs": int(expected_future_pairs - future_price_pairs),
        },
        "zero_inflation_by_cat": zero_by_cat,
        "revenue_share_last28d_eval": {"by_state": rev_by_state, "by_cat": rev_by_cat},
        "zero_weight_bottom_series": {"at_d1913": zero_rev_series_1913, "at_d1941": zero_rev_series_1941},
        "lowest_sales_days": lowest_days,
        "future_eval_events_d1942_d1969": future_events,
        "wrmsse_all_zeros_public_val": round(zero_score.overall, 5),
        "wrmsse_eval_runtime_ms": round(score_ms, 1),
        "audit_total_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = REPORTS_DIR / "data_audit.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
