"""Paths and constants shared by every step of the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TRAIN_FILE = DATA / "train_test.csv"
VALIDATION_FILE = DATA / "validation.csv"
TEMPLATE_FILE = DATA / "validation_predictions_template.csv"
DECEMBER_FILE = DATA / "december_chart_inputs.csv"
PREDICTIONS_FILE = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"
START_DATE = "2025-01-01"  # origin of the trend term (t = years since this date)

# A load is a pricing error if its rate per mile is below 0.7x or above 1.4x
# what a robust first-pass model expects for it. The real distribution has a
# clear gap at both ends (see reports/figures/outlier_ratio.png).
OUTLIER_LOW = 0.7
OUTLIER_HIGH = 1.4

SEED = 42

# LightGBM settings for the structural (lane / equipment / distance / weight) part.
# n_estimators was chosen by time-based backtesting (scripts/backtest.py).
GBM_PARAMS = dict(
    objective="l2",
    learning_rate=0.03,
    n_estimators=1000,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=SEED,
    verbose=-1,
)
