import numpy as np
import pytest

from src.features_v2 import WEEK_SHIFTS, build_bucket_frames, prepare_store_base_panel


def test_bucket_leakage_guard_raises():
    panel = prepare_store_base_panel(
        store_id="CA_4",
        train_start_day=1880,
        train_end_day=1913,
        pred_end_day=1941,
        warmup_days=60,
    )
    # Trying to predict day 1925 with shift=7 would require day 1918 (> 1913) -> must raise!
    with pytest.raises(ValueError, match="Leakage"):
        build_bucket_frames(panel, base_shift=7, train_start_day=1880, train_end_day=1913, pred_start_day=1914, pred_end_day=1925)


def test_all_four_buckets_exact_shift_and_zero_leakage():
    train_end = 1913
    panel = prepare_store_base_panel(
        store_id="CA_4",
        train_start_day=1880,
        train_end_day=train_end,
        pred_end_day=train_end + 28,
        warmup_days=60,
    )
    for w_idx, shift in enumerate(WEEK_SHIFTS):
        p_start = train_end + w_idx * 7 + 1
        p_end = train_end + (w_idx + 1) * 7
        tr, pr = build_bucket_frames(
            panel,
            base_shift=shift,
            train_start_day=1880,
            train_end_day=train_end,
            pred_start_day=p_start,
            pred_end_day=p_end,
        )
        assert tr["day_num"].max() == train_end
        assert pr["day_num"].min() == p_start
        assert pr["day_num"].max() == p_end

        # Verify lag_s0 on the LAST day of the bucket (p_end) equals sales on train_end (p_end - shift == train_end)
        d_last_train = tr.loc[tr["day_num"] == train_end, ["id", "sales"]].set_index("id")["sales"]
        d_last_pred = pr.loc[pr["day_num"] == p_end, ["id", "lag_s0"]].set_index("id")["lag_s0"]
        common = d_last_train.index.intersection(d_last_pred.index)
        assert len(common) > 2500
        np.testing.assert_allclose(d_last_pred.loc[common].to_numpy(), d_last_train.loc[common].to_numpy(), rtol=0, atol=0)
