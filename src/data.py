from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from src.config import CACHE_DIR, DATA_DIR, EVAL_END_DAY, TEST_END_DAY


def ensure_parquet_cache(force: bool = False) -> dict[str, str]:
    """Convert raw competition CSVs into fast, compact Parquet files in data_cache/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "calendar": CACHE_DIR / "calendar.parquet",
        "sell_prices": CACHE_DIR / "sell_prices.parquet",
        "sales_eval": CACHE_DIR / "sales_eval.parquet",
    }

    if force or not paths["calendar"].exists():
        cal = pl.read_csv(DATA_DIR / "calendar.csv")
        cal = cal.with_columns(
            pl.col("d").str.slice(2).cast(pl.Int16).alias("day_num"),
            pl.col("date").str.to_date("%Y-%m-%d"),
            pl.col("wm_yr_wk").cast(pl.Int16),
            pl.col("wday").cast(pl.UInt8),
            pl.col("month").cast(pl.UInt8),
            pl.col("year").cast(pl.Int16),
            pl.col("snap_CA").cast(pl.UInt8),
            pl.col("snap_TX").cast(pl.UInt8),
            pl.col("snap_WI").cast(pl.UInt8),
        )
        cal.write_parquet(paths["calendar"])

    if force or not paths["sell_prices"].exists():
        prices = pl.read_csv(
            DATA_DIR / "sell_prices.csv",
            schema_overrides={
                "wm_yr_wk": pl.Int16,
                "sell_price": pl.Float32,
            },
        )
        prices.write_parquet(paths["sell_prices"])

    if force or not paths["sales_eval"].exists():
        sales = pl.read_csv(DATA_DIR / "sales_train_evaluation.csv")
        day_cols = [c for c in sales.columns if c.startswith("d_")]
        sales = sales.with_columns([pl.col(c).cast(pl.Int16) for c in day_cols])
        sales.write_parquet(paths["sales_eval"])

    return {k: str(v) for k, v in paths.items()}


def load_wide_sales_and_meta() -> tuple[pd.DataFrame, np.ndarray]:
    """Load metadata (item/dept/cat/store/state) and full wide sales array (30490 x 1941)."""
    ensure_parquet_cache()
    sales_pl = pl.read_parquet(CACHE_DIR / "sales_eval.parquet")
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [f"d_{d}" for d in range(1, EVAL_END_DAY + 1)]
    meta_df = sales_pl.select(meta_cols).to_pandas()
    sales_mat = sales_pl.select(day_cols).to_numpy().astype(np.float32, copy=False)
    return meta_df, sales_mat


def load_calendar_and_prices_pd() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_parquet_cache()
    cal = pl.read_parquet(CACHE_DIR / "calendar.parquet").to_pandas()
    prices = pl.read_parquet(CACHE_DIR / "sell_prices.parquet").to_pandas()
    return cal, prices


def load_store_panel(
    store_id: str,
    start_day: int,
    end_day: int,
    drop_unreleased: bool = True,
) -> pl.DataFrame:
    """Build a memory-efficient long-format Polars panel for one store over [start_day .. end_day].

    Days beyond EVAL_END_DAY (1941) are padded with null sales so the exact same feature
    engineering code generates future prediction rows for d_1942..d_1969.
    """
    ensure_parquet_cache()

    sales = pl.read_parquet(CACHE_DIR / "sales_eval.parquet").filter(pl.col("store_id") == store_id)
    state_id = sales["state_id"][0]
    snap_col = f"snap_{state_id}"

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    avail_end = min(end_day, EVAL_END_DAY)
    day_cols = [f"d_{d}" for d in range(start_day, avail_end + 1)]

    if end_day > EVAL_END_DAY:
        future_exprs = [pl.lit(None, dtype=pl.Int16).alias(f"d_{d}") for d in range(EVAL_END_DAY + 1, end_day + 1)]
        sales = sales.with_columns(future_exprs)
        day_cols.extend([f"d_{d}" for d in range(EVAL_END_DAY + 1, end_day + 1)])

    panel = sales.select(id_cols + day_cols).unpivot(
        index=id_cols,
        on=day_cols,
        variable_name="d",
        value_name="sales",
    )

    panel = panel.with_columns(
        pl.col("d").str.slice(2).cast(pl.Int16).alias("day_num"),
        pl.col("sales").cast(pl.Float32),
    ).drop("d")

    cal = pl.read_parquet(CACHE_DIR / "calendar.parquet").select(
        [
            "day_num",
            "date",
            "wm_yr_wk",
            "wday",
            "month",
            "year",
            "event_name_1",
            "event_type_1",
            "event_name_2",
            "event_type_2",
            pl.col(snap_col).alias("snap"),
        ]
    )

    prices = (
        pl.read_parquet(CACHE_DIR / "sell_prices.parquet")
        .filter(pl.col("store_id") == store_id)
        .select(["item_id", "wm_yr_wk", "sell_price"])
    )

    panel = panel.join(cal, on="day_num", how="left")
    panel = panel.join(prices, on=["item_id", "wm_yr_wk"], how="left")

    # Compute item release week (first week with a price in this store)
    release = prices.group_by("item_id").agg(pl.col("wm_yr_wk").min().alias("release_wk"))
    panel = panel.join(release, on="item_id", how="left")

    if drop_unreleased:
        # Keep every contiguous calendar day from the item's release week onward
        # so row-based lag shifts (e.g., shift(28)) always equal exact calendar days.
        panel = panel.filter(
            (pl.col("wm_yr_wk") >= pl.col("release_wk")) | (pl.col("day_num") > EVAL_END_DAY)
        )

    panel = panel.sort(["item_id", "day_num"]).with_columns(
        pl.col("sell_price").forward_fill().over("item_id")
    )
    return panel
