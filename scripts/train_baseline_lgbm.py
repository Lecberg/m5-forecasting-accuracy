from __future__ import annotations

import gc
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import (
    CV_FOLDS,
    EVAL_END_DAY,
    HORIZON,
    MODELS_DIR,
    REPORTS_DIR,
    STORES,
    SUBMISSIONS_DIR,
    TEST_END_DAY,
    VAL_END_DAY,
)
from src.data import load_calendar_and_prices_pd, load_wide_sales_and_meta
from src.features import CAT_COLS, FEATURE_COLS, build_store_features
from src.metrics import WRMSSEEvaluator, compute_last_28d_dollar_sales

TRAIN_WINDOW_DAYS = 730  # 2 full years of active training history per fold

LGBM_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "max_bin": 255,
    "n_jobs": -1,
    "verbose": -1,
    "random_state": 42,
}


def train_and_predict_fold(
    meta_df: pd.DataFrame,
    train_end_day: int,
    pred_end_day: int,
    fixed_n_estimators: dict[str, int] | None = None,
    max_estimators: int = 1200,
    early_stopping_rounds: int = 80,
) -> tuple[np.ndarray, dict[str, int]]:
    """Train 10 per-store LightGBM models and return predictions aligned to meta_df (30490 x 28)."""
    train_start_day = max(1, train_end_day - TRAIN_WINDOW_DAYS + 1)
    id_to_row = {row_id: idx for idx, row_id in enumerate(meta_df["id"].to_numpy())}
    preds_mat = np.zeros((len(meta_df), HORIZON), dtype=np.float32)
    best_iters: dict[str, int] = {}

    for store_id in STORES:
        t_s = time.perf_counter()
        train_df, pred_df = build_store_features(
            store_id=store_id,
            train_start_day=train_start_day,
            train_end_day=train_end_day,
            pred_end_day=pred_end_day,
        )

        X_train = train_df[FEATURE_COLS]
        y_train = train_df["sales"].to_numpy(dtype=np.float32)
        X_pred = pred_df[FEATURE_COLS]

        if fixed_n_estimators is not None:
            n_est = fixed_n_estimators[store_id]
            model = lgb.LGBMRegressor(**LGBM_PARAMS, n_estimators=n_est)
            model.fit(X_train, y_train, categorical_feature=CAT_COLS)
            used_iter = n_est
        else:
            # Use the last 28 days of train_df as internal early-stopping split
            # strictly inside the training window -> zero leakage from pred_df!
            es_cutoff = train_end_day - HORIZON
            fit_mask = train_df["day_num"] <= es_cutoff
            es_mask = train_df["day_num"] > es_cutoff

            model = lgb.LGBMRegressor(**LGBM_PARAMS, n_estimators=max_estimators)
            model.fit(
                X_train.loc[fit_mask],
                y_train[fit_mask.to_numpy()],
                eval_set=[(X_train.loc[es_mask], y_train[es_mask.to_numpy()])],
                categorical_feature=CAT_COLS,
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
            used_iter = int(model.best_iteration_ or max_estimators)
            # Refit on full training window up to train_end_day using the CV-selected iteration count
            refit_iter = max(100, int(round(used_iter * 1.05)))
            model = lgb.LGBMRegressor(**LGBM_PARAMS, n_estimators=refit_iter)
            model.fit(X_train, y_train, categorical_feature=CAT_COLS)
            used_iter = refit_iter

        y_hat = np.clip(model.predict(X_pred), 0.0, None).astype(np.float32)
        best_iters[store_id] = used_iter

        # Place predictions into (30490, 28) matrix
        day_offsets = (pred_df["day_num"].to_numpy() - (train_end_day + 1)).astype(np.int32)
        row_indices = np.fromiter((id_to_row[i] for i in pred_df["id"].to_numpy()), dtype=np.int32, count=len(pred_df))
        preds_mat[row_indices, day_offsets] = y_hat

        elapsed = time.perf_counter() - t_s
        print(
            f"  [{store_id}] train_rows={len(train_df):,} | iters={used_iter:4d} | "
            f"mean_pred={y_hat.mean():.3f} | {elapsed:.1f}s",
            flush=True,
        )

        del train_df, pred_df, X_train, X_pred, model
        gc.collect()

    return preds_mat, best_iters


def main() -> None:
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    meta_df, sales_mat = load_wide_sales_and_meta()
    cal_pd, prices_pd = load_calendar_and_prices_pd()

    day_cols = [f"d_{d}" for d in range(1, sales_mat.shape[1] + 1)]
    sales_df = pd.concat([meta_df[["store_id", "item_id"]], pd.DataFrame(sales_mat, columns=day_cols)], axis=1)

    cv_results: dict[str, dict] = {}
    fold_iters: dict[str, dict[str, int]] = {}
    public_val_preds: np.ndarray | None = None

    for fold_name, train_end in CV_FOLDS:
        print(f"\n=== Fold: {fold_name} (train <= d_{train_end}, val d_{train_end+1}..d_{train_end+HORIZON}) ===", flush=True)
        preds_mat, iters = train_and_predict_fold(
            meta_df=meta_df,
            train_end_day=train_end,
            pred_end_day=train_end + HORIZON,
        )
        fold_iters[fold_name] = iters

        train_sales = sales_mat[:, :train_end]
        y_true = sales_mat[:, train_end : train_end + HORIZON]
        dollars = compute_last_28d_dollar_sales(sales_df, cal_pd, prices_pd, train_end_day=train_end)

        ev = WRMSSEEvaluator(
            meta_df=meta_df[["item_id", "dept_id", "cat_id", "store_id", "state_id"]],
            train_sales=train_sales,
            last_28d_dollar_sales=dollars,
            horizon=HORIZON,
        )
        bd = ev.score(y_true, preds_mat)
        cv_results[fold_name] = {
            "overall": round(bd.overall, 5),
            "by_level": {k: round(v, 5) for k, v in bd.by_level.items()},
            "pred_total_units": round(float(preds_mat.sum()), 1),
            "true_total_units": round(float(y_true.sum()), 1),
            "volume_bias_pct": round(float((preds_mat.sum() / y_true.sum() - 1.0) * 100.0), 2),
        }
        print(
            f"--> Fold {fold_name} WRMSSE = {bd.overall:.5f} | "
            f"L01_Total={bd.by_level['L01_Total']:.5f} | L12_Store_Item={bd.by_level['L12_Store_Item']:.5f} | "
            f"bias={cv_results[fold_name]['volume_bias_pct']:+.2f}%",
            flush=True,
        )

        if fold_name == "public_val":
            public_val_preds = preds_mat
            np.save(MODELS_DIR / "baseline_v1_public_val_preds.npy", preds_mat)

    mean_cv = float(np.mean([cv_results[f]["overall"] for f, _ in CV_FOLDS]))
    print(f"\n=== Mean 3-Fold CV WRMSSE: {mean_cv:.5f} ===", flush=True)

    # Final retrain on all data through d_1941 using median store iterations from CV
    final_iters = {
        s: int(round(np.median([fold_iters[f][s] for f, _ in CV_FOLDS])))
        for s in STORES
    }
    print(f"\n=== Final Retrain (train <= d_{EVAL_END_DAY}, predict d_{EVAL_END_DAY+1}..d_{TEST_END_DAY}) ===", flush=True)
    eval_preds, _ = train_and_predict_fold(
        meta_df=meta_df,
        train_end_day=EVAL_END_DAY,
        pred_end_day=TEST_END_DAY,
        fixed_n_estimators=final_iters,
    )
    np.save(MODELS_DIR / "baseline_v1_eval_preds.npy", eval_preds)

    # Assemble & validate Kaggle submission
    assert public_val_preds is not None
    sub_path = SUBMISSIONS_DIR / "baseline_lgbm_v1.csv"
    sub_audit = build_and_verify_submission(
        meta_df=meta_df,
        sales_mat=sales_mat,
        val_preds=public_val_preds,
        eval_preds=eval_preds,
        out_path=sub_path,
    )

    report = {
        "model": "per_store_lgbm_tweedie_nonrecursive_v1",
        "train_window_days": TRAIN_WINDOW_DAYS,
        "n_features": len(FEATURE_COLS),
        "mean_cv_wrmsse": round(mean_cv, 5),
        "folds": cv_results,
        "final_store_iterations": final_iters,
        "submission_audit": sub_audit,
        "total_runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (REPORTS_DIR / "baseline_lgbm_v1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report to {REPORTS_DIR / 'baseline_lgbm_v1.json'}")
    print(f"Saved submission to {sub_path} ({report['total_runtime_seconds']}s total)")


def build_and_verify_submission(
    meta_df: pd.DataFrame,
    sales_mat: np.ndarray,
    val_preds: np.ndarray,
    eval_preds: np.ndarray,
    out_path,
) -> dict:
    from src.config import DATA_DIR

    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    f_cols = [f"F{i}" for i in range(1, HORIZON + 1)]

    # meta_df["id"] ends with "_evaluation"; construct both id keys explicitly
    eval_ids = meta_df["id"].to_numpy()
    val_ids = np.array([i.replace("_evaluation", "_validation") for i in eval_ids])

    val_df = pd.DataFrame(val_preds, columns=f_cols)
    val_df.insert(0, "id", val_ids)

    eval_df = pd.DataFrame(eval_preds, columns=f_cols)
    eval_df.insert(0, "id", eval_ids)

    combined = pd.concat([val_df, eval_df], ignore_index=True)
    # Align strictly to sample_submission row order
    sub = sample_sub[["id"]].merge(combined, on="id", how="left", validate="one_to_one")

    # Strict verification checks
    assert len(sub) == len(sample_sub) == 60_980, f"Row count mismatch: {len(sub)}"
    assert (sub["id"].to_numpy() == sample_sub["id"].to_numpy()).all(), "ID order mismatch"
    vals = sub[f_cols].to_numpy()
    assert np.isfinite(vals).all(), "Found NaN or Inf in submission"
    assert (vals >= 0.0).all(), "Found negative predictions in submission"

    sub.to_csv(out_path, index=False, float_format="%.5f")

    # Continuity audit: compare last 28 actual days (d_1914..1941) vs predicted d_1942..1969
    last_28_actual_daily = float(sales_mat[:, VAL_END_DAY:EVAL_END_DAY].sum(axis=0).mean())
    eval_pred_daily = float(eval_preds.sum(axis=0).mean())
    ratio = eval_pred_daily / last_28_actual_daily

    audit = {
        "path": str(out_path),
        "rows": int(len(sub)),
        "cols": int(sub.shape[1]),
        "nan_count": int(np.isnan(vals).sum()),
        "min_pred": round(float(vals.min()), 5),
        "max_pred": round(float(vals.max()), 5),
        "last28_actual_mean_daily_total": round(last_28_actual_daily, 1),
        "eval_pred_mean_daily_total": round(eval_pred_daily, 1),
        "eval_to_last28_ratio": round(ratio, 4),
    }
    print("=== Submission Audit ===")
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    main()
