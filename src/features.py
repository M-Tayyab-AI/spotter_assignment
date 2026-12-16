"""Feature engineering.

Two groups of features, matching the two parts of the model:

STRUCTURAL: what makes one load cost more per mile than another on the same day.
  Lane geometry (pickup/delivery coordinates and their difference), distance
  (log), equipment and weight. Coordinates rather than city IDs, because 8
  cities in validation.csv never appear in training: coordinates let the model
  price those lanes from nearby cities.

MARKET: what moves every rate on a given day.
  log(market_index), a linear time trend, and a quarter-end ramp (rates climb
  through the last month of each quarter and reset when the next starts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}

STRUCTURAL = [
    "log_distance",
    "equipment_code",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "delta_lat",
    "delta_lon",
]
MARKET = ["log_market_index", "years_since_start", "quarter_end_ramp"]


def structural(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["log_distance"] = np.log(df["distance"])
    f["equipment_code"] = df["equipment"].map(EQUIPMENT_CODES)
    f["weight"] = df["weight"]
    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        f[col] = df[col]
    f["delta_lat"] = df["delivery_lat"] - df["pickup_lat"]
    f["delta_lon"] = df["delivery_lon"] - df["pickup_lon"]
    return f


def market(df: pd.DataFrame) -> pd.DataFrame:
    """Needs only date and market_index."""
    f = pd.DataFrame(index=df.index)
    date = df["date"]
    f["log_market_index"] = np.log(df["market_index"])
    f["years_since_start"] = (date - pd.Timestamp(config.START_DATE)).dt.days / 365.0
    month_in_quarter = (date.dt.month - 1) % 3 + 1
    f["quarter_end_ramp"] = np.where(month_in_quarter == 3, date.dt.day / date.dt.days_in_month, 0.0)
    return f


def build(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([structural(df), market(df)], axis=1)
