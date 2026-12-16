# Freight Rate Prediction: Spotter ML Engineer assessment

Predicts the posted rate ($) of a truck load from lane, distance, equipment, weight, date and market signals.

**Model:** `log(rate per mile) = LightGBM(lane coordinates, distance, equipment, weight) + linear market part`.
The market part has three terms (log `market_index`, a time trend, and a quarter-end ramp), so it can extrapolate
into Nov-Dec, which the training data never covers.

**Validation:** time-based. Train on Jan-Jun and test on Jul-Aug, then train on Jan-Aug and test on Sep-Oct, to mirror
"train on Jan-Oct, predict Nov-Dec". Results are in `reports/backtest_metrics.csv` and the report.

## Deliverables

| File | What |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for all 12,000 validation loads |
| `data/december_chart_inputs.csv` | December inputs with `predicted_rate` filled |
| `scorer_results/candidate_december.png` | Chart from Spotter's `score.py` |
| `reports/Spotter_Freight_Rate_Report.pdf` | Report: findings, data quality, split and validation, model, December chart (PDF of the `.docx`) |

## Run it

Python 3.10+.

**Data:** Spotter's raw files are not in this repo. Copy `train_test.csv` and `validation.csv` from the assessment
files into `data/` first (`data/december_chart_inputs.csv` and `data/validation_predictions_template.csv` are already
here).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_all.py                  # explore -> backtest -> predict -> score.py -> report
python run_all.py --skip-backtest  # skip the 10-15 min backtest; uses the saved results
```

Or step by step:

```bash
python -m scripts.explore     # data-quality counts, EDA summary, figures
python -m scripts.backtest    # time-based validation vs baselines (writes reports/backtest_*)
python -m scripts.compare_models  # quote_signal by month; Linear Regression, Random Forest, SVR vs LightGBM
python -m scripts.predict     # final fit on Jan-Oct; writes both prediction files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m scripts.build_report
```

## Layout

```
src/
  config.py      paths, outlier cut-offs, LightGBM settings
  data.py        loading + cleaning (weight sign errors, market_index fill)
  features.py    structural features (coordinates, distance, equipment, weight) and market features
  model.py       FreightRateModel: robust outlier pass, then backfitted LightGBM + linear market part
  plotting.py    chart style
scripts/
  explore.py     EDA and data-quality summary
  backtest.py    rolling time-based folds, baselines, random-split contrast, cold-start test
  compare_models.py  quote_signal check, other algorithms on the same folds
  predict.py     final model, validation predictions, December chart inputs
  build_report.py
data/            December inputs (filled) and the template; add train_test.csv and validation.csv here
docs/            Spotter's original readme and instructions
reports/         metrics, figures, report
score.py         Spotter's scorer (unchanged logic)
```

## Data-quality handling (summary)

- **Negative weight** (292 train, 145 validation): a sign error, fixed with `abs()`. A load at -32,000 lb prices like one at +32,000 lb.
- **Missing weight** (300 / 165): left missing; LightGBM handles missing values.
- **Missing market_index** (374 / 249): filled with that day's mean `market_index`. The index is market-wide, and its spread within a day is about 0.025.
- **Mispriced loads** (~1.4%, at 0.2-0.6x or 2-5x the expected rate): flagged by a robust (Huber) first fit and excluded from the final fit.

## December chart inputs

The December file has no coordinates or market signals. Coordinates come from the training data. `market_index` for
each December day is that day's mean across the real December loads in `validation.csv`, so it is measured, not
forecast.

`quote_signal` is not used by the model: it copies the rate in some months, mirrors it in others, and looks like
noise in Nov-Dec (`reports/quote_signal_by_month.csv`).
