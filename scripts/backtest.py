"""Time-based validation of the model against baselines.

Run: python -m scripts.backtest
Writes reports/backtest_metrics.csv, reports/backtest_summary.json and figures.

Split design
------------
The loads to predict (validation.csv) are Nov-Dec 2025, strictly after the
labelled data (Jan-Oct 2025). The honest test is therefore "train on the past,
predict the next two months", repeated on two rolling origins:

    Fold A: train Jan-Jun  -> test Jul-Aug
    Fold B: train Jan-Aug  -> test Sep-Oct   (closest to the real task)

A random 80/20 split is also run, only to show how much it would overstate
accuracy (it lets the model see the same weeks it is tested on).

Cold start: 8 validation cities never appear in training. Fold B is re-run with
8 random training cities removed from its training data and scored on the test
loads that touch them.

Outliers in the test months are labelled once, by a robust fit on all labelled
data, so every model is scored on the same "clean" rows. Metrics are reported
both on clean rows and on all rows.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from matplotlib.ticker import NullFormatter

from src import config, data, features, plotting
from src.model import FreightRateModel
from src.plotting import plt

FOLDS = [("A: Jan-Jun -> Jul-Aug", "2025-07-01", "2025-09-01"),
         ("B: Jan-Aug -> Sep-Oct", "2025-09-01", "2025-11-01")]
DIST_BANDS = [0, 250, 500, 750, 1000, 1500, 2000, 2500, 4000]


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return dict(n=len(y), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                MAPE=100 * np.abs(e / y).mean(), MdAPE=100 * np.median(np.abs(e / y)),
                within_5pct=100 * (np.abs(e / y) <= 0.05).mean(),
                bias_pct=100 * (p.sum() / y.sum() - 1))


# ---------------------------------------------------------------- baselines
def baseline_equipment_distance(train, test):
    band = lambda d: pd.cut(d["distance"], DIST_BANDS)
    t = train.assign(rpm=train[config.TARGET] / train.distance, band=band(train))
    table = t.groupby(["equipment", "band"], observed=True).rpm.median()
    keys = list(zip(test.equipment, band(test)))
    return np.array([table.get(k, t.rpm.median()) for k in keys]) * test.distance.to_numpy()


def baseline_lane_median(train, test):
    t = train.assign(rpm=train[config.TARGET] / train.distance)
    table = t.groupby(["pickup", "delivery", "equipment"]).rpm.median()
    fallback = baseline_equipment_distance(train, test) / test.distance.to_numpy()
    rpm = np.array([table.get(k, np.nan) for k in zip(test.pickup, test.delivery, test.equipment)])
    return np.where(np.isnan(rpm), fallback, rpm) * test.distance.to_numpy()


def baseline_quote(train, test):
    return (test.quote_signal * test.distance).to_numpy()


def naive_lightgbm(train, test):
    """One LightGBM on every raw column, incl. market_index, quote_signal, month."""
    def X(df):
        f = features.build(df)[features.STRUCTURAL].copy()
        f["market_index"] = df.market_index
        f["quote_signal"] = df.quote_signal
        f["month"] = df.date.dt.month
        f["day_of_week"] = df.date.dt.dayofweek
        f["day_of_month"] = df.date.dt.day
        return f
    y = np.log(train[config.TARGET] / train.distance)
    m = LGBMRegressor(**config.GBM_PARAMS).fit(X(train), y)
    return np.exp(m.predict(X(test))) * test.distance.to_numpy()


def main():
    plotting.style()
    tr_raw, va_raw = data.load_train(), data.load_validation()
    train = data.clean(tr_raw, data.daily_market_index(tr_raw, va_raw))

    # One robust labelling of outliers, used to define "clean" test rows for every model.
    print("Labelling outliers on all labelled data ...")
    full = FreightRateModel().fit(train)
    train["is_outlier"] = full.outlier_mask_
    train["outlier_ratio"] = full.outlier_ratio_
    print(f"  outliers: {int(train.is_outlier.sum())} of {len(train)} ({100 * train.is_outlier.mean():.2f}%)")

    rows = []

    def score(fold, model_name, test, pred):
        for subset, mask in [("clean", ~test.is_outlier.to_numpy()), ("all", np.ones(len(test), bool))]:
            rows.append(dict(fold=fold, model=model_name, subset=subset, **metrics(test[config.TARGET][mask], pred[mask])))

    models = {
        "Baseline: equipment x distance-band median": baseline_equipment_distance,
        "Baseline: lane + equipment median": baseline_lane_median,
        "Baseline: quote_signal x distance": baseline_quote,
        "LightGBM, all raw features (naive)": naive_lightgbm,
        "Structure only (no market part)": lambda a, b: FreightRateModel(market_features=[]).fit(a).predict(b),
        "Two-part model (final)": lambda a, b: FreightRateModel().fit(a).predict(b),
    }
    fold_betas = {}
    for fold, start, end in FOLDS:
        fit_rows = train[train.date < start]
        clean_fit = fit_rows[~fit_rows.is_outlier]  # baselines get the same cleaning
        test = train[(train.date >= start) & (train.date < end)]
        for name, fn in models.items():
            print(f"{fold} | {name}")
            if name.startswith("Two-part"):
                m = FreightRateModel().fit(fit_rows)
                pred = m.predict(test)
                fold_betas[fold] = {k: round(float(v), 4) for k, v in m.market_coefficients().items()}
            elif name.startswith("Structure"):
                pred = fn(fit_rows, test)
            else:
                pred = fn(clean_fit, test)
            score(fold, name, test, pred)

    # Random split, for contrast only.
    print("Random 80/20 split | Two-part model")
    rng = np.random.default_rng(config.SEED)
    is_test = rng.random(len(train)) < 0.2
    score("Random 80/20 (for contrast)", "Two-part model (final)", train[is_test],
          FreightRateModel().fit(train[~is_test]).predict(train[is_test]))

    # Cold start: hide 8 cities from training in fold B.
    _, start, end = FOLDS[1]
    cities = sorted(set(train.pickup) | set(train.delivery))
    hidden = list(rng.choice(cities, 8, replace=False))
    touches = lambda df: df.pickup.isin(hidden) | df.delivery.isin(hidden)
    fit_rows = train[(train.date < start) & ~touches(train)]
    test = train[(train.date >= start) & (train.date < end) & touches(train)]
    print(f"Cold start | hidden cities: {hidden}")
    score("B, cold start (8 cities unseen)", "Two-part model (final)", test, FreightRateModel().fit(fit_rows).predict(test))
    score("B, cold start (8 cities unseen)", "Baseline: lane + equipment median", test,
          baseline_lane_median(fit_rows[~fit_rows.is_outlier], test))

    res = pd.DataFrame(rows)
    res.to_csv(config.REPORTS / "backtest_metrics.csv", index=False)
    show = res[res.subset == "clean"].pivot_table(index="model", columns="fold", values="MAPE", sort=False)
    print("\nMAPE % on clean test rows\n", show.round(2).to_string())
    print("\nAll rows\n", res[res.subset == "all"].pivot_table(index="model", columns="fold", values="MAPE", sort=False).round(2).to_string())

    summary = dict(
        outliers_total=int(train.is_outlier.sum()),
        outliers_low=int((train.outlier_ratio < config.OUTLIER_LOW).sum()),
        outliers_high=int((train.outlier_ratio > config.OUTLIER_HIGH).sum()),
        outlier_rate_pct=float(100 * train.is_outlier.mean()),
        hidden_cities_cold_start=hidden,
        market_coefficients_by_fold=fold_betas,
        market_coefficients_full=full.market_coefficients(),
    )
    (config.REPORTS / "backtest_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))

    # ---- Figure: MAPE by model and fold (clean rows) --------------------------------
    order = list(models)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    h = 0.36
    for i, (fold, color) in enumerate(zip([f[0] for f in FOLDS], [plotting.BLUE, plotting.ORANGE])):
        vals = [show.loc[m, fold] for m in order]
        y = np.arange(len(order)) + (i - 0.5) * h
        ax.barh(y, vals, height=h - 0.04, color=color, label=fold)
        for yy, v in zip(y, vals):
            ax.text(v + 0.15, yy, f"{v:.2f}%", va="center", fontsize=8, color=plotting.TEXT_2)
    ax.set_yticks(np.arange(len(order)), order)
    ax.invert_yaxis()
    ax.grid(axis="x", color=plotting.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MAPE on clean test loads (%) - lower is better")
    ax.set_title("Time-based backtest: two-part model is the most accurate in both folds")
    ax.legend(loc="lower right")
    plotting.save(fig, config.FIGURES / "backtest_mape.png")

    # ---- Figure: outlier ratio distribution ------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    bins = np.exp(np.linspace(np.log(0.15), np.log(6), 90))
    ax.hist(train.outlier_ratio, bins=bins, color=plotting.BLUE, log=True)
    for x in (config.OUTLIER_LOW, config.OUTLIER_HIGH):
        ax.axvline(x, color=plotting.ORANGE, lw=1.5, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.3, 0.5, 0.7, 1, 1.4, 2, 3, 5], ["0.2", "0.3", "0.5", "0.7", "1", "1.4", "2", "3", "5"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Posted rate / robust model expectation (log scale)")
    ax.set_ylabel("Loads (log scale)")
    ax.set_title(f"Outliers: {int(train.is_outlier.sum())} loads ({100 * train.is_outlier.mean():.1f}%) "
                 f"priced <0.7x or >1.4x expectation")
    plotting.save(fig, config.FIGURES / "outlier_ratio.png")


if __name__ == "__main__":
    main()
