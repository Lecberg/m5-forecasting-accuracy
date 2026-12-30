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
)
from src.data import load_calendar_and_prices_pd, load_wide_sales_and_meta
from src.features_v2 import (
    CAT_COLS_V2,
    FEATURE_COLS_V2,
    WEEK_SHIFTS,
    build_bucket_frames,
    prepare_store_base_panel,
)
from src.metrics import WRMSSEEvaluator, compute_last_28d_dollar_sales
from scripts.train_baseline_lgbm import build_and_verify_submission

TRAIN_WINDOW_DAYS = 730

LGBM_V2_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "metric": "tweedie",
    "boosting_type": "gbdt",
    "learning_rate": 0.06,
    "n_estimators": 360,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "cat_smooth": 20.0,
    "max_bin": 127,
    "force_col_wise": True,
    "n_jobs": -1,
    "verbose": -1,
    "random_state": 42,
}


def train_and_predict_horizon4w_fold(
    meta_df: pd.DataFrame,
    train_end_day: int,
    pred_end_day: int,
) -> np.ndarray:
    """Train 10 stores x 4 weekly horizon buckets (40 LightGBM models) with zero leakage."""
    train_start_day = max(1, train_end_day - TRAIN_WINDOW_DAYS + 1)
    id_to_row = {row_id: idx for idx, row_id in enumerate(meta_df["id"].to_numpy())}
    preds_mat = np.zeros((len(meta_df), HORIZON), dtype=np.float32)

    for store_id in STORES:
        t_store = time.perf_counter()
        base_panel = prepare_store_base_panel(
            store_id=store_id,
            train_start_day=train_start_day,
            train_end_day=train_end_day,
            pred_end_day=pred_end_day,
        )

        store_pred_means = []
        for w_idx, shift in enumerate(WEEK_SHIFTS):
            p_start = train_end_day + w_idx * 7 + 1
            p_end = train_end_day + (w_idx + 1) * 7

            tr_df, pr_df = build_bucket_frames(
                base_panel=base_panel,
                base_shift=shift,
                train_start_day=train_start_day,
                train_end_day=train_end_day,
                pred_start_day=p_start,
                pred_end_day=p_end,
            )

            model = lgb.LGBMRegressor(**LGBM_V2_PARAMS)
            model.fit(
                tr_df[FEATURE_COLS_V2],
                tr_df["sales"].to_numpy(dtype=np.float32),
                categorical_feature=CAT_COLS_V2,
            )

            y_hat = np.clip(model.predict(pr_df[FEATURE_COLS_V2]), 0.0, None).astype(np.float32)
            store_pred_means.append(float(y_hat.mean()))

            day_offsets = (pr_df["day_num"].to_numpy() - (train_end_day + 1)).astype(np.int32)
            row_indices = np.fromiter(
                (id_to_row[i] for i in pr_df["id"].to_numpy()),
                dtype=np.int32,
                count=len(pr_df),
            )
            preds_mat[row_indices, day_offsets] = y_hat

            del tr_df, pr_df, model

        del base_panel
        gc.collect()
        print(
            f"  [{store_id}] 4 buckets done in {time.perf_counter() - t_store:.1f}s | "
            f"weekly mean preds={[round(m, 3) for m in store_pred_means]}",
            flush=True,
        )

    return preds_mat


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
    public_val_preds: np.ndarray | None = None

    for fold_name, train_end in CV_FOLDS:
        ckpt_path = MODELS_DIR / f"lgbm_v2_{fold_name}_preds.npy"
        print(f"\n=== Fold: {fold_name} (train <= d_{train_end}, val d_{train_end+1}..d_{train_end+HORIZON}) ===", flush=True)
        if ckpt_path.exists():
            print(f"  Loading existing checkpoint {ckpt_path}", flush=True)
            preds_mat = np.load(ckpt_path)
        else:
            preds_mat = train_and_predict_horizon4w_fold(
                meta_df=meta_df,
                train_end_day=train_end,
                pred_end_day=train_end + HORIZON,
            )
            np.save(ckpt_path, preds_mat)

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

        # Also log per-week RMSE and bias diagnostics
        weekly_diag = {}
        for w in range(4):
            slc = slice(w * 7, (w + 1) * 7)
            p_w = preds_mat[:, slc]
            y_w = y_true[:, slc]
            weekly_diag[f"W{w+1}"] = {
                "bias_pct": round(float((p_w.sum() / y_w.sum() - 1.0) * 100.0), 2),
                "rmse": round(float(np.sqrt(np.mean((y_w - p_w) ** 2))), 4),
            }

        cv_results[fold_name] = {
            "overall": round(bd.overall, 5),
            "by_level": {k: round(v, 5) for k, v in bd.by_level.items()},
            "pred_total_units": round(float(preds_mat.sum()), 1),
            "true_total_units": round(float(y_true.sum()), 1),
            "volume_bias_pct": round(float((preds_mat.sum() / y_true.sum() - 1.0) * 100.0), 2),
            "weekly": weekly_diag,
        }
        print(
            f"--> Fold {fold_name} WRMSSE = {bd.overall:.5f} | "
            f"L01_Total={bd.by_level['L01_Total']:.5f} | L12_Store_Item={bd.by_level['L12_Store_Item']:.5f} | "
            f"bias={cv_results[fold_name]['volume_bias_pct']:+.2f}%",
            flush=True,
        )

        if fold_name == "public_val":
            public_val_preds = preds_mat

    mean_cv = float(np.mean([cv_results[f]["overall"] for f, _ in CV_FOLDS]))
    print(f"\n=== Mean 3-Fold CV WRMSSE (v2 4-week horizon): {mean_cv:.5f} ===", flush=True)

    # Final retrain on all data through d_1941
    eval_ckpt = MODELS_DIR / "lgbm_v2_eval_preds.npy"
    print(f"\n=== Final Retrain (train <= d_{EVAL_END_DAY}, predict d_{EVAL_END_DAY+1}..d_{TEST_END_DAY}) ===", flush=True)
    if eval_ckpt.exists():
        print(f"  Loading existing checkpoint {eval_ckpt}", flush=True)
        eval_preds = np.load(eval_ckpt)
    else:
        eval_preds = train_and_predict_horizon4w_fold(
            meta_df=meta_df,
            train_end_day=EVAL_END_DAY,
            pred_end_day=TEST_END_DAY,
        )
        np.save(eval_ckpt, eval_preds)

    assert public_val_preds is not None
    sub_path = SUBMISSIONS_DIR / "lgbm_v2_horizon4w.csv"
    sub_audit = build_and_verify_submission(
        meta_df=meta_df,
        sales_mat=sales_mat,
        val_preds=public_val_preds,
        eval_preds=eval_preds,
        out_path=sub_path,
    )

    report = {
        "model": "per_store_lgbm_tweedie_horizon4w_v2",
        "train_window_days": TRAIN_WINDOW_DAYS,
        "n_features": len(FEATURE_COLS_V2),
        "params": LGBM_V2_PARAMS,
        "mean_cv_wrmsse": round(mean_cv, 5),
        "folds": cv_results,
        "submission_audit": sub_audit,
        "total_runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (REPORTS_DIR / "lgbm_v2_horizon4w.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report to {REPORTS_DIR / 'lgbm_v2_horizon4w.json'}", flush=True)
    print(f"Saved submission to {sub_path} ({report['total_runtime_seconds']}s total)", flush=True)


if __name__ == "__main__":
    main()
