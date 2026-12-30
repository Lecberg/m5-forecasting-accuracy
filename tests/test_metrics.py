import numpy as np
import pandas as pd

from src.metrics import WRMSSEEvaluator


def _make_toy_hierarchy():
    meta = pd.DataFrame(
        [
            {"item_id": "FOODS_1_001", "dept_id": "FOODS_1", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"},
            {"item_id": "FOODS_1_002", "dept_id": "FOODS_1", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"},
            {"item_id": "HOBBIES_1_001", "dept_id": "HOBBIES_1", "cat_id": "HOBBIES", "store_id": "TX_1", "state_id": "TX"},
        ]
    )
    # Series 0 starts at day 0; Series 1 has 2 leading zeros then active; Series 2 starts at day 0
    train_sales = np.array(
        [
            [2, 4, 2, 4, 2, 4],       # diffs = [2,-2,2,-2,2] -> mean sq diff = 4.0
            [0, 0, 1, 3, 1, 3],       # active from idx 2: [1,3,1,3], diffs=[2,-2,2] -> mean sq diff = 4.0
            [1, 1, 2, 2, 3, 3],       # diffs = [0,1,0,1,0] -> mean sq diff = 2/5 = 0.4
        ],
        dtype=np.float32,
    )
    dollars = np.array([100.0, 50.0, 50.0], dtype=np.float64)
    return meta, train_sales, dollars


def test_exact_perfect_prediction_is_zero():
    meta, train_sales, dollars = _make_toy_hierarchy()
    ev = WRMSSEEvaluator(meta, train_sales, dollars, horizon=2)
    y_true = np.array([[2.0, 3.0], [1.0, 2.0], [3.0, 4.0]])
    res = ev.score(y_true, y_true.copy())
    assert res.overall == 0.0
    assert all(v == 0.0 for v in res.by_level.values())


def test_leading_zero_exclusion_in_scale():
    meta, train_sales, dollars = _make_toy_hierarchy()
    ev = WRMSSEEvaluator(meta, train_sales, dollars, horizon=2)
    # Bottom level is the last 3 series (L12)
    bottom_scales = ev.scales[-3:]
    np.testing.assert_allclose(bottom_scales, [4.0, 4.0, 0.4], rtol=1e-6)


def test_weights_sum_to_one_and_equal_per_level():
    meta, train_sales, dollars = _make_toy_hierarchy()
    ev = WRMSSEEvaluator(meta, train_sales, dollars, horizon=2)
    np.testing.assert_allclose(ev.weights.sum(), 1.0, atol=1e-12)
    for _, _, slc in ev.level_slices:
        np.testing.assert_allclose(ev.weights[slc].sum(), 1.0 / 12.0, atol=1e-12)


def test_known_analytical_score():
    meta, train_sales, dollars = _make_toy_hierarchy()
    ev = WRMSSEEvaluator(meta, train_sales, dollars, horizon=2)
    y_true = np.array([[2.0, 4.0], [1.0, 3.0], [3.0, 3.0]])
    # Constant error of +2 on bottom series 0 only, 0 on others
    y_pred = y_true.copy()
    y_pred[0] += 2.0

    # At L12: err_0 = -2 -> mse_0 = 4.0, scale_0 = 4.0 -> rmsse_0 = 1.0, weight_in_level = 100/200 = 0.5
    res = ev.score(y_true, y_pred)
    np.testing.assert_allclose(res.by_level["L12_Store_Item"], 0.5, rtol=1e-6)
    # Overall must equal exact arithmetic mean of the 12 level scores
    np.testing.assert_allclose(res.overall, np.mean(list(res.by_level.values())), rtol=1e-12)
