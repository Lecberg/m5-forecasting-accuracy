from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from src.data import load_store_panel

WEEK_SHIFTS = [7, 14, 21, 28]

CAT_COLS_V2 = [
    "item_id",
    "dept_id",
    "cat_id",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "next_event_type_1",
    "prev_event_type_1",
]

FEATURE_COLS_V2 = [
    # Identifiers & hierarchy
    "item_id",
    "dept_id",
    "cat_id",
    # Calendar, SNAP & event lead/lag
    "wday",
    "day_of_month",
    "week_of_year",
    "month",
    "year",
    "is_weekend",
    "snap",
    "snap_x_foods",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "next_event_type_1",
    "prev_event_type_1",
    "is_christmas",
    "release_age_wks",
    # Prices
    "sell_price",
    "price_max",
    "price_min",
    "price_ratio_max",
    "price_ratio_min",
    "price_momentum_w",
    "price_momentum_m",
    "price_cents",
    "price_rel_dept",
    # Item lags anchored at horizon-safe shift S in {7, 14, 21, 28}
    "lag_s0",
    "lag_s1",
    "lag_s2",
    "lag_s3",
    "lag_s7",
    "lag_s14",
    "lag_s21",
    "lag_s28",
    "lag_364",
    # Item multi-scale rolling stats shifted by S
    "rmean_7",
    "rmean_14",
    "rmean_28",
    "rmean_60",
    "rmean_180",
    "rstd_7",
    "rstd_28",
    "rstd_60",
    "rnonzero_14",
    "rnonzero_28",
    "rnonzero_60",
    # Item trend & same-weekday seasonality
    "trend_7_28",
    "trend_28_180",
    "diff_7_28",
    "weekday_rmean_4w",
    "weekday_rmean_8w",
    "weekday_ratio",
    "days_since_sale",
    # Store & department aggregate momentum shifted by S (crucial for Level 1-9 WRMSSE)
    "dept_rmean_7",
    "dept_rmean_28",
    "dept_trend_7_28",
    "store_rmean_7",
    "store_rmean_28",
    "store_trend_7_28",
]


def prepare_store_base_panel(
    store_id: str,
    train_start_day: int,
    train_end_day: int,
    pred_end_day: int,
    warmup_days: int = 375,
) -> pl.DataFrame:
    """Load one store panel ONCE and attach all shift-independent calendar, price & mask columns.

    All sales strictly after `train_end_day` are masked to null in `sales_known`.
    """
    panel_start = max(1, train_start_day - warmup_days)
    panel = load_store_panel(
        store_id=store_id,
        start_day=panel_start,
        end_day=pred_end_day,
        drop_unreleased=True,
    )

    # Mask sales after train_end_day to prevent ANY target leakage
    panel = panel.with_columns(
        pl.when(pl.col("day_num") <= train_end_day)
        .then(pl.col("sales"))
        .otherwise(None)
        .alias("sales_known")
    )

    # Calendar event lead/lag computed on unique calendar days, then joined cleanly
    day_events = (
        panel.select(["day_num", "event_type_1"])
        .unique(subset=["day_num"])
        .sort("day_num")
        .with_columns(
            pl.col("event_type_1").fill_null("NONE").shift(-1).fill_null("NONE").alias("next_event_type_1"),
            pl.col("event_type_1").fill_null("NONE").shift(1).fill_null("NONE").alias("prev_event_type_1"),
        )
        .select(["day_num", "next_event_type_1", "prev_event_type_1"])
    )
    panel = panel.join(day_events, on="day_num", how="left")

    # Calendar & lifecycle features
    panel = panel.with_columns(
        pl.col("date").dt.day().cast(pl.UInt8).alias("day_of_month"),
        pl.col("date").dt.week().cast(pl.UInt8).alias("week_of_year"),
        pl.col("wday").is_in([1, 2]).cast(pl.UInt8).alias("is_weekend"),
        ((pl.col("snap") > 0) & (pl.col("cat_id") == "FOODS")).cast(pl.UInt8).alias("snap_x_foods"),
        (pl.col("event_name_1") == "Christmas").fill_null(False).cast(pl.UInt8).alias("is_christmas"),
        (pl.col("wm_yr_wk") - pl.col("release_wk")).cast(pl.Int16).alias("release_age_wks"),
        pl.col("event_name_1").fill_null("NONE"),
        pl.col("event_type_1").fill_null("NONE"),
        pl.col("event_name_2").fill_null("NONE"),
        pl.col("event_type_2").fill_null("NONE"),
    )

    # Price features (expanding min/max up to current day -> leak-free)
    dept_price = panel.group_by(["dept_id", "wm_yr_wk"]).agg(
        pl.col("sell_price").mean().cast(pl.Float32).alias("_dept_mean_price")
    )
    panel = panel.join(dept_price, on=["dept_id", "wm_yr_wk"], how="left")

    panel = panel.with_columns(
        pl.col("sell_price").cum_max().over("item_id").alias("price_max"),
        pl.col("sell_price").cum_min().over("item_id").alias("price_min"),
        pl.col("sell_price").shift(7).over("item_id").alias("_price_lag7"),
        pl.col("sell_price").shift(28).over("item_id").alias("_price_lag28"),
        (pl.col("sell_price") - pl.col("sell_price").floor()).cast(pl.Float32).alias("price_cents"),
        (pl.col("sell_price") / pl.col("_dept_mean_price")).cast(pl.Float32).alias("price_rel_dept"),
    ).with_columns(
        (pl.col("sell_price") / pl.col("price_max")).cast(pl.Float32).alias("price_ratio_max"),
        (pl.col("sell_price") / pl.col("price_min")).cast(pl.Float32).alias("price_ratio_min"),
        (pl.col("sell_price") / pl.col("_price_lag7")).cast(pl.Float32).alias("price_momentum_w"),
        (pl.col("sell_price") / pl.col("_price_lag28")).cast(pl.Float32).alias("price_momentum_m"),
    ).drop(["_price_lag7", "_price_lag28", "_dept_mean_price"])

    # Precompute daily days_since_sale on sales_known (will be shifted by S per bucket!)
    panel = panel.with_columns(
        pl.when(pl.col("sales_known") > 0)
        .then(pl.col("day_num"))
        .otherwise(None)
        .forward_fill()
        .over("item_id")
        .alias("_last_sale_day")
    ).with_columns(
        (pl.col("day_num") - pl.col("_last_sale_day"))
        .clip(0, 180)
        .cast(pl.Float32)
        .alias("_days_since_sale_raw")
    ).drop("_last_sale_day")

    # Precompute daily department & store known totals (sum of sales_known; null when day > train_end_day)
    dept_daily = (
        panel.group_by(["dept_id", "day_num"])
        .agg(
            pl.when(pl.col("day_num").first() <= train_end_day)
            .then(pl.col("sales_known").sum())
            .otherwise(None)
            .cast(pl.Float32)
            .alias("_dept_sales_known")
        )
        .sort(["dept_id", "day_num"])
    )
    store_daily = (
        panel.group_by("day_num")
        .agg(
            pl.when(pl.col("day_num").first() <= train_end_day)
            .then(pl.col("sales_known").sum())
            .otherwise(None)
            .cast(pl.Float32)
            .alias("_store_sales_known")
        )
        .sort("day_num")
    )

    panel = panel.join(dept_daily, on=["dept_id", "day_num"], how="left")
    panel = panel.join(store_daily, on="day_num", how="left")
    panel = panel.sort(["item_id", "day_num"])
    return panel


def build_bucket_frames(
    base_panel: pl.DataFrame,
    base_shift: int,
    train_start_day: int,
    train_end_day: int,
    pred_start_day: int,
    pred_end_day: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive horizon-bucket features shifted by `base_shift` (7, 14, 21, or 28).

    Invariant: pred_end_day - base_shift <= train_end_day -> strictly zero target leakage.
    """
    if pred_end_day - base_shift > train_end_day:
        raise ValueError(
            f"Leakage detected: pred_end_day ({pred_end_day}) - base_shift ({base_shift}) "
            f"> train_end_day ({train_end_day})"
        )

    s = base_shift
    sk = pl.col("sales_known")
    sk_s = sk.shift(s).over("item_id")
    sk_nz_s = (sk > 0).cast(pl.Float32).shift(s).over("item_id")

    # Department & store rolling features computed on unique daily tables first (exact, fast)
    dept_agg = (
        base_panel.select(["dept_id", "day_num", "_dept_sales_known"])
        .unique(subset=["dept_id", "day_num"])
        .sort(["dept_id", "day_num"])
        .with_columns(
            pl.col("_dept_sales_known").shift(s).over("dept_id").alias("_ds")
        )
        .with_columns(
            pl.col("_ds").rolling_mean(window_size=7, min_samples=1).over("dept_id").cast(pl.Float32).alias("dept_rmean_7"),
            pl.col("_ds").rolling_mean(window_size=28, min_samples=1).over("dept_id").cast(pl.Float32).alias("dept_rmean_28"),
        )
        .with_columns(
            ((pl.col("dept_rmean_7") + 1.0) / (pl.col("dept_rmean_28") + 1.0)).cast(pl.Float32).alias("dept_trend_7_28")
        )
        .select(["dept_id", "day_num", "dept_rmean_7", "dept_rmean_28", "dept_trend_7_28"])
    )

    store_agg = (
        base_panel.select(["day_num", "_store_sales_known"])
        .unique(subset=["day_num"])
        .sort("day_num")
        .with_columns(
            pl.col("_store_sales_known").shift(s).alias("_ss")
        )
        .with_columns(
            pl.col("_ss").rolling_mean(window_size=7, min_samples=1).cast(pl.Float32).alias("store_rmean_7"),
            pl.col("_ss").rolling_mean(window_size=28, min_samples=1).cast(pl.Float32).alias("store_rmean_28"),
        )
        .with_columns(
            ((pl.col("store_rmean_7") + 1.0) / (pl.col("store_rmean_28") + 1.0)).cast(pl.Float32).alias("store_trend_7_28")
        )
        .select(["day_num", "store_rmean_7", "store_rmean_28", "store_trend_7_28"])
    )

    feat = base_panel.with_columns(
        sk_s.alias("lag_s0"),
        sk.shift(s + 1).over("item_id").alias("lag_s1"),
        sk.shift(s + 2).over("item_id").alias("lag_s2"),
        sk.shift(s + 3).over("item_id").alias("lag_s3"),
        sk.shift(s + 7).over("item_id").alias("lag_s7"),
        sk.shift(s + 14).over("item_id").alias("lag_s14"),
        sk.shift(s + 21).over("item_id").alias("lag_s21"),
        sk.shift(s + 28).over("item_id").alias("lag_s28"),
        sk.shift(s + 35).over("item_id").alias("_lag_s35"),
        sk.shift(s + 42).over("item_id").alias("_lag_s42"),
        sk.shift(s + 49).over("item_id").alias("_lag_s49"),
        sk.shift(364).over("item_id").alias("lag_364"),
        sk_s.rolling_mean(window_size=7, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_7"),
        sk_s.rolling_mean(window_size=14, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_14"),
        sk_s.rolling_mean(window_size=28, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_28"),
        sk_s.rolling_mean(window_size=60, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_60"),
        sk_s.rolling_mean(window_size=180, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_180"),
        sk_s.rolling_std(window_size=7, min_samples=2).over("item_id").cast(pl.Float32).alias("rstd_7"),
        sk_s.rolling_std(window_size=28, min_samples=2).over("item_id").cast(pl.Float32).alias("rstd_28"),
        sk_s.rolling_std(window_size=60, min_samples=2).over("item_id").cast(pl.Float32).alias("rstd_60"),
        sk_nz_s.rolling_mean(window_size=14, min_samples=1).over("item_id").cast(pl.Float32).alias("rnonzero_14"),
        sk_nz_s.rolling_mean(window_size=28, min_samples=1).over("item_id").cast(pl.Float32).alias("rnonzero_28"),
        sk_nz_s.rolling_mean(window_size=60, min_samples=1).over("item_id").cast(pl.Float32).alias("rnonzero_60"),
        pl.col("_days_since_sale_raw").shift(s).over("item_id").alias("days_since_sale"),
    ).with_columns(
        ((pl.col("rmean_7") + 0.01) / (pl.col("rmean_28") + 0.01)).cast(pl.Float32).alias("trend_7_28"),
        ((pl.col("rmean_28") + 0.01) / (pl.col("rmean_180") + 0.01)).cast(pl.Float32).alias("trend_28_180"),
        (pl.col("rmean_7") - pl.col("rmean_28")).cast(pl.Float32).alias("diff_7_28"),
        pl.mean_horizontal(["lag_s0", "lag_s7", "lag_s14", "lag_s21"]).cast(pl.Float32).alias("weekday_rmean_4w"),
        pl.mean_horizontal(
            ["lag_s0", "lag_s7", "lag_s14", "lag_s21", "lag_s28", "_lag_s35", "_lag_s42", "_lag_s49"]
        )
        .cast(pl.Float32)
        .alias("weekday_rmean_8w"),
    ).with_columns(
        ((pl.col("weekday_rmean_4w") + 0.01) / (pl.col("rmean_28") + 0.01)).cast(pl.Float32).alias("weekday_ratio")
    )

    feat = feat.join(dept_agg, on=["dept_id", "day_num"], how="left")
    feat = feat.join(store_agg, on="day_num", how="left")

    keep_cols = ["id", "day_num", "sales"] + FEATURE_COLS_V2
    feat = feat.filter(
        ((pl.col("day_num") >= train_start_day) & (pl.col("day_num") <= train_end_day))
        | ((pl.col("day_num") >= pred_start_day) & (pl.col("day_num") <= pred_end_day))
    ).select(keep_cols)

    df = feat.to_pandas()
    for c in CAT_COLS_V2:
        df[c] = df[c].astype("category")

    train_df = df.loc[df["day_num"] <= train_end_day].reset_index(drop=True)
    pred_df = df.loc[(df["day_num"] >= pred_start_day) & (df["day_num"] <= pred_end_day)].reset_index(drop=True)
    return train_df, pred_df
