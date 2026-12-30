from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from src.data import load_store_panel

CAT_COLS = [
    "item_id",
    "dept_id",
    "cat_id",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]

FEATURE_COLS = [
    # Identifiers & hierarchy
    "item_id",
    "dept_id",
    "cat_id",
    # Calendar & exogenous
    "wday",
    "day_of_month",
    "week_of_year",
    "month",
    "year",
    "is_weekend",
    "snap",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "is_christmas",
    "release_age_wks",
    # Prices
    "sell_price",
    "price_max",
    "price_min",
    "price_ratio_max",
    "price_momentum_w",
    "price_momentum_m",
    "price_cents",
    # Horizon-safe (>= 28d) sales lags & rolling statistics
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_49",
    "lag_56",
    "lag_364",
    "weekday_rmean_4w_s28",
    "rmean_7_s28",
    "rmean_14_s28",
    "rmean_28_s28",
    "rmean_60_s28",
    "rmean_180_s28",
    "rstd_28_s28",
    "rstd_60_s28",
    "rnonzero_28_s28",
    "rnonzero_60_s28",
]


def build_store_features(
    store_id: str,
    train_start_day: int,
    train_end_day: int,
    pred_end_day: int,
    warmup_days: int = 370,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build leak-free train and prediction feature frames for a single store.

    All target sales after `train_end_day` are masked to null BEFORE computing lags or
    rolling statistics, guaranteeing zero leakage from the prediction window.
    """
    panel_start = max(1, train_start_day - warmup_days)
    panel = load_store_panel(
        store_id=store_id,
        start_day=panel_start,
        end_day=pred_end_day,
        drop_unreleased=True,
    )

    # Mask sales after train_end_day before any lag/rolling feature computation
    panel = panel.with_columns(
        pl.when(pl.col("day_num") <= train_end_day)
        .then(pl.col("sales"))
        .otherwise(None)
        .alias("sales_known")
    )

    # Calendar & lifecycle features
    panel = panel.with_columns(
        pl.col("date").dt.day().cast(pl.UInt8).alias("day_of_month"),
        pl.col("date").dt.week().cast(pl.UInt8).alias("week_of_year"),
        pl.col("wday").is_in([1, 2]).cast(pl.UInt8).alias("is_weekend"),  # Sat=1, Sun=2 in M5
        (pl.col("event_name_1") == "Christmas").fill_null(False).cast(pl.UInt8).alias("is_christmas"),
        (pl.col("wm_yr_wk") - pl.col("release_wk")).cast(pl.Int16).alias("release_age_wks"),
        pl.col("event_name_1").fill_null("NONE"),
        pl.col("event_type_1").fill_null("NONE"),
        pl.col("event_name_2").fill_null("NONE"),
        pl.col("event_type_2").fill_null("NONE"),
    )

    # Price features (prices are known in advance across the 28-day window)
    # Use cumulative/expanding min & max up to current day to avoid future price leakage
    panel = panel.with_columns(
        pl.col("sell_price").cum_max().over("item_id").alias("price_max"),
        pl.col("sell_price").cum_min().over("item_id").alias("price_min"),
        pl.col("sell_price").shift(7).over("item_id").alias("_price_lag7"),
        pl.col("sell_price").shift(28).over("item_id").alias("_price_lag28"),
        (pl.col("sell_price") - pl.col("sell_price").floor()).cast(pl.Float32).alias("price_cents"),
    ).with_columns(
        (pl.col("sell_price") / pl.col("price_max")).cast(pl.Float32).alias("price_ratio_max"),
        (pl.col("sell_price") / pl.col("_price_lag7")).cast(pl.Float32).alias("price_momentum_w"),
        (pl.col("sell_price") / pl.col("_price_lag28")).cast(pl.Float32).alias("price_momentum_m"),
    ).drop(["_price_lag7", "_price_lag28"])

    # Horizon-safe (>= 28 days) sales lags & rolling features over item_id
    # Because panel is sorted by (item_id, day_num) with contiguous post-release days,
    # shift(28) accesses strictly <= train_end_day for every prediction day in [train_end+1 .. train_end+28].
    s28 = pl.col("sales_known").shift(28).over("item_id")
    s28_nz = (pl.col("sales_known") > 0).cast(pl.Float32).shift(28).over("item_id")

    panel = panel.with_columns(
        s28.alias("lag_28"),
        pl.col("sales_known").shift(35).over("item_id").alias("lag_35"),
        pl.col("sales_known").shift(42).over("item_id").alias("lag_42"),
        pl.col("sales_known").shift(49).over("item_id").alias("lag_49"),
        pl.col("sales_known").shift(56).over("item_id").alias("lag_56"),
        pl.col("sales_known").shift(364).over("item_id").alias("lag_364"),
        s28.rolling_mean(window_size=7, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_7_s28"),
        s28.rolling_mean(window_size=14, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_14_s28"),
        s28.rolling_mean(window_size=28, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_28_s28"),
        s28.rolling_mean(window_size=60, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_60_s28"),
        s28.rolling_mean(window_size=180, min_samples=1).over("item_id").cast(pl.Float32).alias("rmean_180_s28"),
        s28.rolling_std(window_size=28, min_samples=2).over("item_id").cast(pl.Float32).alias("rstd_28_s28"),
        s28.rolling_std(window_size=60, min_samples=2).over("item_id").cast(pl.Float32).alias("rstd_60_s28"),
        s28_nz.rolling_mean(window_size=28, min_samples=1).over("item_id").cast(pl.Float32).alias("rnonzero_28_s28"),
        s28_nz.rolling_mean(window_size=60, min_samples=1).over("item_id").cast(pl.Float32).alias("rnonzero_60_s28"),
    ).with_columns(
        pl.mean_horizontal(["lag_28", "lag_35", "lag_42", "lag_49"]).cast(pl.Float32).alias("weekday_rmean_4w_s28"),
    )

    keep_cols = ["id", "day_num", "sales"] + FEATURE_COLS
    panel = panel.select(keep_cols)

    # Convert to pandas once and assign consistent categorical dtypes across train & pred splits
    df = panel.filter(pl.col("day_num") >= train_start_day).to_pandas()
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train_df = df.loc[df["day_num"] <= train_end_day].reset_index(drop=True)
    pred_df = df.loc[(df["day_num"] > train_end_day) & (df["day_num"] <= pred_end_day)].reset_index(drop=True)
    return train_df, pred_df
