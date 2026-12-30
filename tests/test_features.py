import numpy as np

from src.features import build_store_features


def test_no_target_leakage_and_contiguous_days():
    train_df, pred_df = build_store_features(
        store_id="CA_4",
        train_start_day=1850,
        train_end_day=1913,
        pred_end_day=1941,
        warmup_days=60,
    )
    assert train_df["day_num"].max() == 1913
    assert pred_df["day_num"].min() == 1914
    assert pred_df["day_num"].max() == 1941

    # Verify lag_28 on day 1941 equals sales on day 1913 for every item present on both days
    d1913 = train_df.loc[train_df["day_num"] == 1913, ["id", "sales"]].set_index("id")["sales"]
    d1941 = pred_df.loc[pred_df["day_num"] == 1941, ["id", "lag_28"]].set_index("id")["lag_28"]
    common = d1913.index.intersection(d1941.index)
    assert len(common) > 2500
    np.testing.assert_allclose(d1941.loc[common].to_numpy(), d1913.loc[common].to_numpy(), rtol=0, atol=0)
