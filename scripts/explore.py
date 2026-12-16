"""Exploratory analysis: data-quality counts and the figures used in the report.

Run: python -m scripts.explore
Writes reports/data_quality.csv, reports/eda_summary.json and reports/figures/*.png
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config, data, plotting
from src.plotting import plt


def main():
    plotting.style()
    train_raw, val_raw = data.load_train(), data.load_validation()
    quality = data.quality_summary(train_raw, val_raw)
    quality.to_csv(config.REPORTS / "data_quality.csv", index=False)
    print(quality.to_string(index=False))

    daily_mi = data.daily_market_index(train_raw, val_raw)
    train = data.clean(train_raw, daily_mi)
    train["rpm"] = train[config.TARGET] / train["distance"]
    train["lane"] = train["pickup"] + " -> " + train["delivery"]

    # How far is the market_index of one load from that day's mean? (justifies the daily fill)
    within_day_sd = train_raw.groupby("date")["market_index"].std().mean()

    lanes_train = set(train["lane"])
    val_lane = val_raw["pickup"] + " -> " + val_raw["delivery"]
    new_cities = sorted((set(val_raw["pickup"]) | set(val_raw["delivery"]))
                        - (set(train_raw["pickup"]) | set(train_raw["delivery"])))
    touches_new = val_raw["pickup"].isin(new_cities) | val_raw["delivery"].isin(new_cities)

    summary = {
        "train_rows": len(train),
        "validation_rows": len(val_raw),
        "cities": int(pd.concat([train_raw.pickup, train_raw.delivery]).nunique()),
        "rpm_median": float(train.rpm.median()),
        "rpm_p01": float(train.rpm.quantile(0.01)),
        "rpm_p99": float(train.rpm.quantile(0.99)),
        "rpm_min": float(train.rpm.min()),
        "rpm_max": float(train.rpm.max()),
        "max_posted_rate": float(train[config.TARGET].max()),
        "market_index_within_day_sd": float(within_day_sd),
        "market_index_overall_sd": float(train_raw.market_index.std()),
        "validation_cities_not_in_train": new_cities,
        "validation_rows_touching_new_cities": int(touches_new.sum()),
        "validation_rows_on_unseen_lanes": int((~val_lane.isin(lanes_train)).sum()),
        "december_lane_loads_in_train": int(((train.pickup == "Lexington") & (train.delivery == "Fort Wayne")).sum()),
        "rpm_median_by_equipment": train.groupby("equipment").rpm.median().round(3).to_dict(),
        "rpm_median_by_month": train.groupby(train.date.dt.month).rpm.median().round(3).to_dict(),
        "market_index_mean_by_month": pd.concat([train_raw, val_raw]).groupby(
            pd.concat([train_raw, val_raw]).date.dt.month).market_index.mean().round(3).to_dict(),
        "corr_quote_signal_x_distance_vs_rate": float(np.corrcoef(train.quote_signal * train.distance, train[config.TARGET])[0, 1]),
        "corr_distance_vs_rate": float(np.corrcoef(train.distance, train[config.TARGET])[0, 1]),
        "corr_quote_signal_vs_rpm": float(np.corrcoef(train.quote_signal, train.rpm)[0, 1]),
    }
    (config.REPORTS / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # --- Figure: rate per mile vs distance, by equipment ---------------------------
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bands = pd.cut(train.distance, [0, 250, 500, 750, 1000, 1500, 2000, 2500, 3500])
    for eq, color in [("Reefer", plotting.ORANGE), ("Flatbed", plotting.AQUA), ("Dry Van", plotting.BLUE)]:
        s = train[train.equipment == eq].groupby(bands[train.equipment == eq], observed=True).rpm.median()
        mids = [iv.mid for iv in s.index]
        ax.plot(mids, s.values, color=color, lw=2, marker="o", ms=4)
        ax.annotate(eq, (mids[-1], s.values[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=plotting.TEXT_2, fontsize=9)
    ax.set_title("Rate per mile falls with distance; Reefer > Flatbed > Dry Van")
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("Median rate per mile ($)")
    ax.set_xlim(0, 3500)
    plotting.save(fig, config.FIGURES / "rpm_by_distance.png")

    # --- Figure: market_index by day, train + validation -----------------------------
    both = pd.concat([train_raw.assign(part="train"), val_raw.assign(part="validation")])
    d = both.groupby("date").agg(mi=("market_index", "mean"))
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(d.index, d.mi, color=plotting.BLUE, lw=1.2)
    ax.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color=plotting.GRAY, alpha=0.12, lw=0)
    ax.text(pd.Timestamp("2025-11-03"), d.mi.max(), "validation.csv\n(Nov-Dec)", va="top", fontsize=8.5,
            color=plotting.TEXT_2)
    ax.set_title("market_index: weekly cycle on a seasonal swing (daily mean)")
    ax.set_ylabel("market_index")
    plotting.save(fig, config.FIGURES / "market_index_daily.png")


if __name__ == "__main__":
    main()
