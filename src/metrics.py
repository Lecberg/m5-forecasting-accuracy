from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse

LEVEL_SPECS: list[tuple[int, str, list[str]]] = [
    (1, "Total", []),
    (2, "State", ["state_id"]),
    (3, "Store", ["store_id"]),
    (4, "Category", ["cat_id"]),
    (5, "Department", ["dept_id"]),
    (6, "State_Category", ["state_id", "cat_id"]),
    (7, "State_Department", ["state_id", "dept_id"]),
    (8, "Store_Category", ["store_id", "cat_id"]),
    (9, "Store_Department", ["store_id", "dept_id"]),
    (10, "Item", ["item_id"]),
    (11, "State_Item", ["state_id", "item_id"]),
    (12, "Store_Item", ["item_id", "store_id"]),
]


@dataclass
class WRMSSEBreakdown:
    overall: float
    by_level: dict[str, float]


class WRMSSEEvaluator:
    """Exact vectorized M5 WRMSSE evaluator across all 12 hierarchy levels (42,840 series).

    Follows the official M5 Accuracy competition definition:
    - 12 aggregation levels weighted equally (1/12 each).
    - Within each level, series are weighted by cumulative dollar sales over the last 28
      days of the training window.
    - Each series' RMSSE denominator is the mean squared 1-day difference computed from
      its first non-zero sales day through the end of the training window.
    """

    def __init__(
        self,
        meta_df: pd.DataFrame,
        train_sales: np.ndarray,
        last_28d_dollar_sales: np.ndarray,
        horizon: int = 28,
    ) -> None:
        if train_sales.ndim != 2:
            raise ValueError("train_sales must be 2D (n_bottom_series, n_train_days)")
        if train_sales.shape[0] != len(meta_df):
            raise ValueError("meta_df length must match train_sales.shape[0]")
        if last_28d_dollar_sales.shape != (len(meta_df),):
            raise ValueError("last_28d_dollar_sales must be 1D with length equal to n_bottom_series")

        self.n_bottom = len(meta_df)
        self.horizon = horizon

        self.rollup_matrix, self.level_slices = self._build_rollup_matrix(meta_df)
        self.n_total = self.rollup_matrix.shape[0]

        # Aggregate historical sales across all 12 levels -> (n_total, n_train_days)
        agg_train = self.rollup_matrix @ train_sales.astype(np.float32, copy=False)
        self.scales = self._compute_scales(agg_train)

        # Aggregate dollar sales for weights -> (n_total,)
        agg_dollars = self.rollup_matrix @ last_28d_dollar_sales.astype(np.float64, copy=False)
        total_dollars = float(agg_dollars[0])
        if total_dollars <= 0.0:
            raise ValueError("Total last-28-day dollar sales must be positive.")

        self.weights = (agg_dollars / total_dollars) / 12.0

        # Active mask: zero-weight or zero-scale series contribute 0
        self.valid_mask = (self.weights > 0.0) & (self.scales > 0.0)

    @staticmethod
    def _build_rollup_matrix(
        meta_df: pd.DataFrame,
    ) -> tuple[sparse.csr_matrix, list[tuple[int, str, slice]]]:
        n_bottom = len(meta_df)
        row_indices: list[np.ndarray] = []
        col_indices: list[np.ndarray] = []
        level_slices: list[tuple[int, str, slice]] = []

        row_offset = 0
        bottom_cols = np.arange(n_bottom, dtype=np.int32)

        for level_num, level_name, group_cols in LEVEL_SPECS:
            if not group_cols:
                n_groups = 1
                codes = np.zeros(n_bottom, dtype=np.int32)
            elif level_num == 12:
                n_groups = n_bottom
                codes = bottom_cols
            elif len(group_cols) == 1:
                codes, uniques = pd.factorize(meta_df[group_cols[0]], sort=True)
                n_groups = len(uniques)
                codes = codes.astype(np.int32, copy=False)
            else:
                # Deterministic multi-column grouping
                tuples = list(zip(*(meta_df[c].to_numpy() for c in group_cols)))
                codes, uniques = pd.factorize(pd.Index(tuples), sort=True)
                n_groups = len(uniques)
                codes = codes.astype(np.int32, copy=False)

            row_indices.append(codes + row_offset)
            col_indices.append(bottom_cols)
            level_slices.append((level_num, level_name, slice(row_offset, row_offset + n_groups)))
            row_offset += n_groups

        all_rows = np.concatenate(row_indices)
        all_cols = np.concatenate(col_indices)
        data = np.ones(len(all_rows), dtype=np.float32)

        mat = sparse.csr_matrix((data, (all_rows, all_cols)), shape=(row_offset, n_bottom), dtype=np.float32)
        return mat, level_slices

    @staticmethod
    def _compute_scales(agg_train: np.ndarray) -> np.ndarray:
        """Compute M5 scale denominator S_i per aggregated series (excluding leading zeros)."""
        n_series, n_days = agg_train.shape
        if n_days < 2:
            raise ValueError("Need at least 2 training days to compute naive-1 scale.")

        nonzero = agg_train > 0
        has_nonzero = nonzero.any(axis=1)
        first_nz = np.argmax(nonzero, axis=1)  # 0 if all zeros

        diffs_sq = np.diff(agg_train.astype(np.float64), axis=1) ** 2  # (n_series, n_days - 1)

        # Mask out diffs strictly before first_nz (leading zero-to-zero diffs are 0 anyway,
        # so numerator sum is identical, only the denominator count changes!)
        # Verify: for t <= first_nz, Y_{t-1} = 0 and Y_t = 0 for t < first_nz.
        # At t = first_nz (diff index first_nz - 1), Y_{first_nz} - Y_{first_nz - 1} = Y_{first_nz} - 0,
        # which is BEFORE the active period starts and MUST be excluded!
        diff_indices = np.arange(n_days - 1, dtype=np.int32)[None, :]
        active_diff_mask = diff_indices >= first_nz[:, None]
        # Sum of squared diffs over active period t = first_nz + 1 .. n_days - 1
        sum_sq = np.where(active_diff_mask, diffs_sq, 0.0).sum(axis=1)
        counts = (n_days - 1) - first_nz

        scales = np.zeros(n_series, dtype=np.float64)
        valid = has_nonzero & (counts > 0)
        scales[valid] = sum_sq[valid] / counts[valid]
        return scales

    def score(self, y_true: np.ndarray, y_pred: np.ndarray) -> WRMSSEBreakdown:
        """Score bottom-level predictions of shape (n_bottom, horizon)."""
        if y_true.shape != (self.n_bottom, self.horizon):
            raise ValueError(f"Expected y_true shape {(self.n_bottom, self.horizon)}, got {y_true.shape}")
        if y_pred.shape != (self.n_bottom, self.horizon):
            raise ValueError(f"Expected y_pred shape {(self.n_bottom, self.horizon)}, got {y_pred.shape}")

        err = (y_true.astype(np.float64) - y_pred.astype(np.float64))
        agg_err = self.rollup_matrix @ err  # linear operator: R(y - y_hat) = Ry - R y_hat
        mse = np.mean(agg_err ** 2, axis=1)

        rmsse = np.zeros(self.n_total, dtype=np.float64)
        rmsse[self.valid_mask] = np.sqrt(mse[self.valid_mask] / self.scales[self.valid_mask])

        weighted = self.weights * rmsse
        overall = float(weighted.sum())

        by_level: dict[str, float] = {}
        for level_num, level_name, slc in self.level_slices:
            # Multiply by 12 so each level score is on the same ~0.5-1.0 scale as overall WRMSSE
            by_level[f"L{level_num:02d}_{level_name}"] = float(weighted[slc].sum() * 12.0)

        return WRMSSEBreakdown(overall=overall, by_level=by_level)


def compute_last_28d_dollar_sales(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    train_end_day: int,
    window: int = 28,
) -> np.ndarray:
    """Compute cumulative dollar sales per bottom series over [train_end_day - window + 1 .. train_end_day]."""
    start_day = train_end_day - window + 1
    day_cols = [f"d_{d}" for d in range(start_day, train_end_day + 1)]

    cal_sub = calendar_df.loc[calendar_df["d"].isin(day_cols), ["d", "wm_yr_wk"]].copy()
    cal_sub["d"] = pd.Categorical(cal_sub["d"], categories=day_cols, ordered=True)
    cal_sub = cal_sub.sort_values("d")

    weeks = cal_sub["wm_yr_wk"].unique()
    prices_sub = prices_df.loc[prices_df["wm_yr_wk"].isin(weeks), ["store_id", "item_id", "wm_yr_wk", "sell_price"]]

    # Pivot prices to (store_id, item_id) x wm_yr_wk for fast vectorized lookup
    price_pivot = prices_sub.pivot(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")

    # Align rows with sales_df order
    keys = pd.MultiIndex.from_frame(sales_df[["store_id", "item_id"]])
    aligned_prices_by_week = price_pivot.reindex(keys)

    # Expand weekly prices to the 28 daily columns
    day_weeks: Sequence[int] = cal_sub["wm_yr_wk"].to_numpy()
    daily_prices = aligned_prices_by_week[day_weeks].to_numpy(dtype=np.float64)
    daily_prices = np.nan_to_num(daily_prices, nan=0.0)

    daily_sales = sales_df[day_cols].to_numpy(dtype=np.float64)
    return (daily_sales * daily_prices).sum(axis=1)
