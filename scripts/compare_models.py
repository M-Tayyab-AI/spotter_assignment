"""Two supporting checks for the modelling decisions.

Run after backtest (it reuses the market coefficients estimated in each fold):
    python -m scripts.compare_models
Writes reports/model_comparison.csv, reports/quote_signal_by_month.csv and
reports/figures/quote_signal_by_month.png

1. quote_signal month by month. It tracks the rate almost perfectly in some
   months, mirrors it in others, and is noise in August. Nov-Dec has no target,
   so there it is compared with the final model's predicted rate per mile.
2. Other algorithms on the same folds, cleaning and test loads. Each is run
   with structural + market features in one model, and with structural features
   only plus the linear market part used by the final model.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src import config, data, features, plotting
from src.model import FreightRateModel
from src.plotting import plt

TEST_WINDOWS = [("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]

ALGORITHMS = {
    "Linear Regression": lambda: LinearRegression(),
    "Random Forest": lambda: RandomForestRegressor(300, min_samples_leaf=3, max_features=0.5,
                                                   n_jobs=-1, random_state=config.SEED),
    "SVR (RBF kernel)": lambda: make_pipeline(StandardScaler(), SVR(C=1.0, epsilon=0.02, cache_size=1500)),
    "LightGBM": lambda: LGBMRegressor(**config.GBM_PARAMS),
}


def quote_signal_by_month(train, validation, model):
    clean = train[~model.outlier_mask_]
    actual = (clean[config.TARGET] / clean["distance"]).groupby(clean.date.dt.month)
    rows = [dict(month=m, compared_with="actual rate per mile", n=len(r),
                 corr=r.corr(clean.loc[r.index, "quote_signal"])) for m, r in actual]
    predicted = pd.Series(model.predict(validation) / validation["distance"].to_numpy(), index=validation.index)
    rows += [dict(month=m, compared_with="model rate per mile", n=len(r),
                  corr=r.corr(validation.loc[r.index, "quote_signal"]))
             for m, r in predicted.groupby(validation.date.dt.month)]
    return pd.DataFrame(rows)


def compare(train, outlier):
    X = features.build(train)
    X["weight"] = X["weight"].fillna(X["weight"].median())  # these models cannot take missing values
    X["is_reefer"] = (X["equipment_code"] == 1).astype(float)
    X["is_flatbed"] = (X["equipment_code"] == 2).astype(float)
    X["quote_signal"] = train["quote_signal"]
    structural = [c for c in features.STRUCTURAL if c != "equipment_code"] + ["is_reefer", "is_flatbed"]
    y = np.log(train[config.TARGET] / train["distance"])
    betas = json.loads((config.REPORTS / "backtest_summary.json").read_text())["market_coefficients_by_fold"]

    rows = []
    for (fold, beta), (start, end) in zip(betas.items(), TEST_WINDOWS):
        fit = (train.date < start) & ~outlier
        test = (train.date >= start) & (train.date < end) & ~outlier
        market = pd.Series(X[features.MARKET].to_numpy() @ np.array([beta[k] for k in features.MARKET]), X.index)

        def score(name, setup, log_pred):
            ape = np.abs(np.exp(log_pred - y[test]) - 1)
            rows.append(dict(fold=fold, algorithm=name, setup=setup, MAPE=100 * ape.mean(),
                             MAE=(ape * train.loc[test, config.TARGET]).mean(), within_5pct=100 * (ape <= 0.05).mean()))
            print(rows[-1], flush=True)

        for name, make in ALGORITHMS.items():
            cols = structural + features.MARKET
            score(name, "one model", make().fit(X.loc[fit, cols], y[fit]).predict(X.loc[test, cols]))
            m = make().fit(X.loc[fit, structural], y[fit] - market[fit])
            score(name, "two-part", m.predict(X.loc[test, structural]) + market[test])
        for name in ("Linear Regression", "LightGBM"):
            cols = structural + features.MARKET + ["quote_signal"]
            score(name, "one model + quote_signal",
                  ALGORITHMS[name]().fit(X.loc[fit, cols], y[fit]).predict(X.loc[test, cols]))
    return pd.DataFrame(rows)


def main():
    plotting.style()
    tr_raw, va_raw = data.load_train(), data.load_validation()
    daily_mi = data.daily_market_index(tr_raw, va_raw)
    train, validation = data.clean(tr_raw, daily_mi), data.clean(va_raw, daily_mi)
    model = FreightRateModel().fit(train)

    q = quote_signal_by_month(train, validation, model)
    q.to_csv(config.REPORTS / "quote_signal_by_month.csv", index=False)
    print(q.round(3).to_string(index=False))
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov*", "Dec*"]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.bar(names, q["corr"], color=plotting.BLUE, width=0.6)
    for i, v in enumerate(q["corr"]):
        ax.text(i, v + (0.04 if v >= 0 else -0.04), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=8, color=plotting.TEXT_2)
    ax.axhline(0, color="#bfbfbf", lw=0.8)
    ax.set_ylim(-1.25, 1.25)
    ax.set_ylabel("Correlation")
    ax.set_title("quote_signal vs rate per mile: the relationship flips, then disappears")
    plotting.save(fig, config.FIGURES / "quote_signal_by_month.png")

    res = compare(train, model.outlier_mask_)
    res.to_csv(config.REPORTS / "model_comparison.csv", index=False)
    print(res.pivot_table(index=["algorithm", "setup"], columns="fold", values=["MAPE", "within_5pct"],
                          sort=False).round(2).to_string())


if __name__ == "__main__":
    main()
