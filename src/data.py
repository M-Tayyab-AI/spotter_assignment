"""Loading and cleaning.

Data-quality fixes applied here (each is explained in the report):
  * weight < 0       -> sign error, use the absolute value (negative loads price
                        exactly like positive loads of the same magnitude).
  * weight == NaN    -> left missing; LightGBM routes missing values natively.
  * market_index NaN -> filled with that day's mean market_index. The index is a
                        market-wide daily value (spread within a day is ~0.025),
                        so the daily mean is a near-exact fill.
Rate outliers are handled in model.py (flagged with a robust first pass, then
excluded from the final fit).
"""
from __future__ import annotations

import pandas as pd

from . import config


def read(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy Spotter's train_test.csv and validation.csv "
            "into the data/ folder (see README)."
        )
    return pd.read_csv(path, parse_dates=["date"])


def load_train() -> pd.DataFrame:
    return read(config.TRAIN_FILE)


def load_validation() -> pd.DataFrame:
    return read(config.VALIDATION_FILE)


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per calendar day across all given loads.

    market_index is an input feature that both files carry, so pooling train and
    validation to estimate the daily level uses no target information.
    """
    pooled = pd.concat([f[["date", "market_index"]] for f in frames])
    return pooled.groupby("date")["market_index"].mean()


def clean(df: pd.DataFrame, daily_mi: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["weight_was_negative"] = out["weight"] < 0
    out["weight"] = out["weight"].abs()
    out["market_index_was_missing"] = out["market_index"].isna()
    out["market_index"] = out["market_index"].fillna(out["date"].map(daily_mi))
    return out


def quality_summary(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Counts of each data-quality issue, for the report."""
    rows = []
    for name, df in [("train_test", train), ("validation", validation)]:
        rows.append(
            dict(
                file=name,
                rows=len(df),
                weight_missing=int(df["weight"].isna().sum()),
                weight_negative=int((df["weight"] < 0).sum()),
                weight_zero=int((df["weight"] == 0).sum()),
                market_index_missing=int(df["market_index"].isna().sum()),
                duplicate_ids=int(df["load_id"].duplicated().sum()),
            )
        )
    return pd.DataFrame(rows)
