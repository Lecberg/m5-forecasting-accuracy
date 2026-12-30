from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "m5-forecasting-accuracy"
CACHE_DIR = ROOT_DIR / "data_cache"
MODELS_DIR = ROOT_DIR / "models"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"
REPORTS_DIR = ROOT_DIR / "reports"

HORIZON = 28
NUM_BOTTOM_SERIES = 30_490
NUM_TOTAL_SERIES = 42_840
VAL_END_DAY = 1913
EVAL_END_DAY = 1941
TEST_END_DAY = 1969

# Rolling-origin CV folds: (name, train_end_day) -> validates [train_end_day+1 .. train_end_day+28]
CV_FOLDS = [
    ("yoy_season", 1548),   # Validates d_1549..d_1576 (late May-June 2015, matching d_1942..d_1969 season)
    ("recent_m1", 1885),    # Validates d_1886..d_1913
    ("public_val", 1913),   # Validates d_1914..d_1941 (exact competition validation window)
]

STORES = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3",
]
