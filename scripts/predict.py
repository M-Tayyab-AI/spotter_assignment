"""Fit the final model on all labelled data and write both deliverables.

Run: python -m scripts.predict
Writes:
  validation_predictions.csv            (load_id,predicted_rate; 12,000 rows)
  data/december_chart_inputs.csv        (predicted_rate filled; 7 columns kept)
  reports/final_model.json, reports/december_predictions_detail.csv
  reports/figures/daily_level.png, reports/figures/december_curve.png

December chart inputs carry only pickup, delivery, distance, equipment, weight
and date. The model also needs:
  * coordinates      -> looked up from the training data (fixed per city).
  * market_index     -> that day's mean market_index across the real December
                        loads in validation.csv. The index is market-wide (its
                        spread within a day is ~0.025), so this is a measured
                        value for each date, not a forecast.
quote_signal is not used by the model, so it needs no fill.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config, data, features, plotting
from src.model import FreightRateModel
from src.plotting import plt


def city_coordinates(*frames) -> pd.DataFrame:
    parts = []
    for f in frames:
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).groupby("city")[["lat", "lon"]].median()
    return coords


def december_frame(raw: pd.DataFrame, daily_mi: pd.Series, coords: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    for side in ["pickup", "delivery"]:
        df[f"{side}_lat"] = df[side].map(coords["lat"])
        df[f"{side}_lon"] = df[side].map(coords["lon"])
    df["market_index"] = df["date"].map(daily_mi)
    assert df[["pickup_lat", "delivery_lat", "market_index"]].notna().all().all(), "December fill failed"
    return df


def main():
    plotting.style()
    tr_raw, va_raw = data.load_train(), data.load_validation()
    daily_mi = data.daily_market_index(tr_raw, va_raw)
    train = data.clean(tr_raw, daily_mi)
    validation = data.clean(va_raw, daily_mi)

    print("Fitting final model on all labelled loads (Jan-Oct 2025) ...")
    model = FreightRateModel().fit(train)
    print(f"  outliers excluded: {int(model.outlier_mask_.sum())}")
    print(f"  market coefficients: {model.market_coefficients()}")

    # ---- validation predictions -------------------------------------------------------
    template = pd.read_csv(config.TEMPLATE_FILE)
    pred = pd.Series(model.predict(validation), index=validation["load_id"])
    out = template[["load_id"]].copy()
    out["predicted_rate"] = out["load_id"].map(pred).round(2)
    assert out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    assert len(out) == 12_000 and out["load_id"].is_unique
    out.to_csv(config.PREDICTIONS_FILE, index=False)
    print(f"Wrote {config.PREDICTIONS_FILE.name}: {len(out)} rows, "
          f"rate ${out.predicted_rate.min():,.0f}-${out.predicted_rate.max():,.0f}, median ${out.predicted_rate.median():,.0f}")

    # ---- December chart ---------------------------------------------------------------
    dec_raw = pd.read_csv(config.DECEMBER_FILE)
    columns = list(dec_raw.columns)
    coords = city_coordinates(tr_raw, va_raw)
    dec = december_frame(dec_raw, daily_mi, coords)
    dec_pred = model.predict(dec)
    dec_raw["predicted_rate"] = np.round(dec_pred, 2)
    dec_raw[columns].to_csv(config.DECEMBER_FILE, index=False)

    X = features.market(dec)
    detail = dec[["date", "market_index"]].copy()
    detail["quarter_end_ramp"] = X["quarter_end_ramp"].values
    detail["predicted_rate"] = dec_pred.round(2)
    detail["rate_per_mile"] = (dec_pred / 360).round(4)
    detail.to_csv(config.REPORTS / "december_predictions_detail.csv", index=False)
    print(detail.to_string(index=False))

    lane_hist = train[(train.pickup == "Lexington") & (train.delivery == "Fort Wayne")
                      & (train.equipment == "Dry Van") & ~model.outlier_mask_]
    hist_rpm = lane_hist[config.TARGET] / lane_hist["distance"]

    # ---- daily level: actual vs model, with the Nov-Dec forecast -----------------------
    Xtr = features.build(train)
    clean = ~model.outlier_mask_
    struct = model.gbm_.predict(Xtr[features.STRUCTURAL])
    y = np.log(train[config.TARGET] / train["distance"])
    actual_level = pd.Series((y - struct)[clean].to_numpy(), index=train.date[clean]).groupby(level=0).mean()
    days = pd.DataFrame({"date": pd.date_range("2025-01-01", "2025-12-31")})
    days["market_index"] = days["date"].map(daily_mi)
    Mday = features.market(days)[model.market_features].to_numpy()
    fitted = pd.Series((Mday - model.market_mean_) @ model.beta_, index=days.date)
    offset = actual_level.mean() - fitted[actual_level.index].mean()
    to_pct = lambda s: 100 * (np.exp(s) - 1)

    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.plot(actual_level.index, to_pct(actual_level), color=plotting.GRAY, lw=0, marker="o", ms=2.2,
            label="Actual daily level (Jan-Oct, after lane/equipment/weight effects)")
    ax.plot(fitted.index[fitted.index < "2025-11-01"], to_pct(fitted[fitted.index < "2025-11-01"] + offset),
            color=plotting.BLUE, lw=1.6,
            label=f"Market part of model: {model.beta_[0]:.2f}·log(market_index) + trend + quarter-end ramp")
    ax.plot(fitted.index[fitted.index >= "2025-11-01"], to_pct(fitted[fitted.index >= "2025-11-01"] + offset),
            color=plotting.ORANGE, lw=1.8, label="Model, Nov-Dec (market_index from validation.csv)")
    ax.axhline(0, color="#bfbfbf", lw=0.8)
    ax.set_ylabel("Rate level vs average (%)")
    ax.set_title("Daily market level: the three-term market part tracks it closely")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8, ncol=1)
    plotting.save(fig, config.FIGURES / "daily_level.png")

    summary = dict(
        n_train=len(train),
        n_outliers_excluded=int(model.outlier_mask_.sum()),
        market_coefficients=model.market_coefficients(),
        validation_pred_summary=out.predicted_rate.describe().round(2).to_dict(),
        validation_pred_rpm_by_month=pd.Series(pred.values / validation.distance.values)
        .groupby(validation.date.dt.month.values).median().round(4).to_dict(),
        train_rpm_by_month_clean=(train[config.TARGET] / train.distance)[clean].groupby(train.date.dt.month[clean]).median().round(4).to_dict(),
        december=dict(min=float(dec_pred.min()), max=float(dec_pred.max()), mean=float(dec_pred.mean()),
                      first=float(dec_pred[0]), last=float(dec_pred[-1])),
        lexington_fort_wayne_dry_van_history=dict(n=len(lane_hist), rpm_median=float(hist_rpm.median()),
                                                  rpm_min=float(hist_rpm.min()), rpm_max=float(hist_rpm.max())),
    )
    (config.REPORTS / "final_model.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
