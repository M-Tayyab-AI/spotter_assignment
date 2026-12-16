"""Build the submission report (DOCX) from the pipeline's outputs.

Run after explore, backtest, predict and score.py:  python -m scripts.build_report
Every number in the report is read from reports/*.json / *.csv, so the report
always matches the code that produced the predictions.
"""
from __future__ import annotations

import json

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src import config

AUTHOR = "Tayyab Mazhar"  # shown under the title
OUT = config.REPORTS / "Spotter_Freight_Rate_Report.docx"
CHART = config.ROOT / "scorer_results" / "candidate_december.png"
FIG = config.FIGURES
INK = RGBColor(0x19, 0x19, 0x19)
INK_2 = RGBColor(0x55, 0x55, 0x55)


def load():
    eda = json.loads((config.REPORTS / "eda_summary.json").read_text())
    bt = json.loads((config.REPORTS / "backtest_summary.json").read_text())
    final = json.loads((config.REPORTS / "final_model.json").read_text())
    quality = pd.read_csv(config.REPORTS / "data_quality.csv").set_index("file")
    metrics = pd.read_csv(config.REPORTS / "backtest_metrics.csv")
    quote = pd.read_csv(config.REPORTS / "quote_signal_by_month.csv").set_index("month")["corr"]
    alt = pd.read_csv(config.REPORTS / "model_comparison.csv")
    return eda, bt, final, quality, metrics, quote, alt


# ------------------------------------------------------------------ helpers
def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Inches(0.9))
    sec.top_margin = sec.bottom_margin = Inches(0.8)
    st = doc.styles["Normal"]
    st.font.name, st.font.size, st.font.color.rgb = "Calibri", Pt(10.5), INK
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.line_spacing = 1.1
    for name, size, before in [("Title", 20, 0), ("Heading 1", 14, 14), ("Heading 2", 11.5, 10)]:
        s = doc.styles[name]
        s.font.name, s.font.size, s.font.bold, s.font.color.rgb = "Calibri", Pt(size), True, INK
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(4)
        s.paragraph_format.keep_with_next = True
        rpr = s.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(attr), "Calibri")
    # remove theme colour / border on the Title style
    title_ppr = doc.styles["Title"].element.get_or_add_pPr()
    for b in title_ppr.findall(qn("w:pBdr")):
        title_ppr.remove(b)


def para(doc, text, bold_lead=None, style=None, size=None, color=None, italic=False):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    return p


def bullet(doc, text, bold_lead=None):
    return para(doc, text, bold_lead=bold_lead, style="List Bullet")


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(doc, header, rows, widths, bold_rows=()):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.size = True, Pt(9)
        shade(c, "EDEFF1")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
            r.bold = ri in bold_rows
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path, caption, width=6.5):
    doc.add_picture(str(path), width=Inches(width))
    para(doc, caption, size=9, color=INK_2, italic=True)


# ------------------------------------------------------------------ report
def main():
    eda, bt, final, q, m, quote, alt = load()
    beta = final["market_coefficients"]
    clean = m[m.subset == "clean"]
    allr = m[m.subset == "all"]
    folds = ["A: Jan-Jun -> Jul-Aug", "B: Jan-Aug -> Sep-Oct"]
    get = lambda df, model, fold, col="MAPE": df[(df.model == model) & (df.fold == fold)][col].iloc[0]
    FINAL, LANE = "Two-part model (final)", "Baseline: lane + equipment median"
    rand = get(clean, FINAL, "Random 80/20 (for contrast)")
    cold_m = get(clean, FINAL, "B, cold start (8 cities unseen)")
    cold_b = get(clean, LANE, "B, cold start (8 cities unseen)")
    dec = final["december"]
    ca, cb = (bt["market_coefficients_by_fold"][f] for f in folds)
    hist = final["lexington_fort_wayne_dry_van_history"]

    doc = Document()
    setup(doc)
    doc.add_paragraph("Freight Rate Prediction: Approach, Validation and December Forecast", style="Title")
    para(doc, f"Spotter Machine Learning Engineer assessment  |  {AUTHOR}", color=INK_2, size=10)

    # ---- summary
    doc.add_heading("Summary", level=1)
    bullet(doc, f" log(rate per mile) = LightGBM(lane coordinates, distance, equipment, weight) + "
                f"a three-term linear market part ({beta['log_market_index']:.3f}·log market_index, "
                f"+{100 * beta['years_since_start']:.1f}%/year trend, +{100 * beta['quarter_end_ramp']:.1f}% quarter-end ramp).",
           "Model.")
    bullet(doc, f" Trained on Jan-Jun or Jan-Aug, tested on the next two months: "
                f"{get(clean, FINAL, folds[0]):.2f}% and {get(clean, FINAL, folds[1]):.2f}% MAPE on clean loads, against "
                f"{get(clean, LANE, folds[0]):.2f}% / {get(clean, LANE, folds[1]):.2f}% for a lane-median baseline "
                f"and {get(clean, 'LightGBM, all raw features (naive)', folds[0]):.2f}% / "
                f"{get(clean, 'LightGBM, all raw features (naive)', folds[1]):.2f}% for a LightGBM fed every raw column. "
                f"In the Sep-Oct test, {get(clean, FINAL, folds[1], 'within_5pct'):.1f}% of clean loads were predicted "
                f"within ±5% of the posted rate ({get(clean, LANE, folds[1], 'within_5pct'):.1f}% for the baseline).",
           "Validation (time-based).")
    bullet(doc, f" Negative weights (sign errors), missing weights and market_index, and "
                f"{bt['outliers_total']} mispriced loads ({bt['outlier_rate_pct']:.1f}%) that were removed from training.",
           "Data quality.")
    bullet(doc, f" Lexington to Fort Wayne, Dry Van, 32,000 lb: ${dec['min']:,.0f} to ${dec['max']:,.0f} "
                f"(mean ${dec['mean']:,.0f}), a weekly market cycle on a rising quarter-end trend.",
           "December forecast.")

    # ---- data
    doc.add_heading("1. Key findings from the data", level=1)
    para(doc, f"{eda['train_rows']:,} labelled loads (Jan-Oct 2025) and {eda['validation_rows']:,} loads to predict "
              f"(Nov-Dec 2025) across {eda['cities'] + len(eda['validation_cities_not_in_train'])} cities and three equipment types. Median rate per mile is "
              f"${eda['rpm_median']:.2f}; 98% of loads sit between ${eda['rpm_p01']:.2f} and ${eda['rpm_p99']:.2f}.")
    bullet(doc, f" Distance alone correlates {eda['corr_distance_vs_rate']:.2f} with the rate. Per mile, short hauls cost "
                f"more and Reefer > Flatbed > Dry Van (medians ${eda['rpm_median_by_equipment']['Reefer']:.2f}, "
                f"${eda['rpm_median_by_equipment']['Flatbed']:.2f}, ${eda['rpm_median_by_equipment']['Dry Van']:.2f}). "
                "Heavier loads price about 6% higher per mile than light ones.",
           "Distance and equipment drive most of the price.")
    bullet(doc, f" Over the full year quote_signal correlates only {eda['corr_quote_signal_vs_rpm']:.2f} with rate per mile, "
                f"but that average hides a switch. In January, February, March, June and September it almost copies the rate "
                f"(correlation {quote[[1, 2, 3, 6, 9]].min():+.3f} or higher); in April, May, July and October it mirrors it "
                f"({quote[[4, 5, 7, 10]].max():+.3f} or lower); in August it is noise ({quote[8]:+.2f}). In November and December "
                f"it is also uncorrelated with the model's predicted rate per mile ({quote[11]:+.2f} and {quote[12]:+.2f}), so "
                "it looks like noise in the months to predict. A model that trusts it would look excellent in some months "
                "and fail here, so the final model does not use it.",
           "quote_signal is a trap.")
    figure(doc, FIG / "quote_signal_by_month.png",
           "Figure 1. Correlation of quote_signal with rate per mile, by month (clean loads). "
           "*Nov-Dec have no target, so they are compared with the final model's predictions.", 5.4)
    bullet(doc, f" market_index is a market-wide daily value (spread within a day {eda['market_index_within_day_sd']:.3f} "
                f"vs {eda['market_index_overall_sd']:.3f} overall) with a clear weekly cycle (high mid-week, low at weekends) "
                "on a seasonal swing. Its day-to-day moves track the rate level closely; its month-to-month level is partly "
                "confounded with season (it is low in September while rates are high).",
           "market_index is a daily market signal.")
    bullet(doc, " After lane and load effects, rates rise through each quarter-end month (March, June, September) by about "
                "4% and reset when the next quarter starts, on top of a gradual upward trend through the year. "
                "December is a quarter-end month.",
           "Quarter-end ramp and trend.")
    bullet(doc, f" {len(eda['validation_cities_not_in_train'])} validation cities never appear in training "
                f"({', '.join(eda['validation_cities_not_in_train'])}): {eda['validation_rows_touching_new_cities']:,} "
                "validation loads. The model therefore uses coordinates, not city IDs, so it can price new cities from "
                "their location.",
           "New cities in the prediction set.")
    figure(doc, FIG / "rpm_by_distance.png", "Figure 2. Median rate per mile by distance band and equipment (training data).", 5.6)

    # ---- data quality
    doc.add_heading("2. Data-quality issues and fixes", level=1)
    tq, vq = q.loc["train_test"], q.loc["validation"]
    table(doc, ["Issue", "Train", "Validation", "Fix and evidence"], [
        ["Negative weight (e.g. -47,500 lb)", int(tq.weight_negative), int(vq.weight_negative),
         "Sign error: use |weight|. Negative loads price the same as positive loads of the same size."],
        ["Missing weight", int(tq.weight_missing), int(vq.weight_missing),
         "Left missing; LightGBM routes missing values natively (their rates are normal)."],
        ["Missing market_index", int(tq.market_index_missing), int(vq.market_index_missing),
         "Filled with that day's mean market_index (pooled over both files; an input, not the target)."],
        ["Mispriced loads (rate <0.7x or >1.4x the expected rate)", bt["outliers_total"], "n/a",
         f"Flagged by a robust (Huber) first fit; {bt['outliers_low']} too low (mostly 0.2-0.6x), "
         f"{bt['outliers_high']} too high (mostly 2-5x). "
         "Spread evenly across months, equipment and distance, so treated as entry errors and excluded from training."],
        ["Duplicate load IDs", int(tq.duplicate_ids), int(vq.duplicate_ids), "None found."],
    ], [1.6, 0.55, 0.75, 3.8])
    figure(doc, FIG / "outlier_ratio.png",
           "Figure 3. Posted rate divided by a robust model's expectation. Real loads form a tight peak around 1; "
           "the two separate clusters are pricing errors. Dashed lines are the 0.7x / 1.4x cut-offs.", 5.6)

    # ---- validation
    doc.add_heading("3. Train/test split and validation approach", level=1)
    para(doc, "The loads to predict (Nov-Dec) all come after the labelled data (Jan-Oct), so the test must also be "
              "\"train on the past, predict the next two months\". A random split would let the model see the same weeks "
              "it is tested on and overstate accuracy. I used two rolling-origin folds:")
    bullet(doc, " train on January-June, test on July-August.", "Fold A:")
    bullet(doc, " train on January-August, test on September-October. This is the closest match to the real task.", "Fold B:")
    para(doc, "Every model is scored on the same test loads. Test-month outliers are labelled once, by a robust fit on all "
              "labelled data, and results are shown on clean loads (what the model can predict) and on all loads. "
              "The model form and settings were chosen while looking at these same Jan-Oct months, so the scores may be "
              "slightly optimistic; the Nov-Dec labels are the only untouched test. Two extra checks:")
    bullet(doc, f" the same model scores {rand:.2f}% MAPE on a random 80/20 split, better than either time-based fold. "
                "A random split would have overstated the accuracy to expect on Nov-Dec.", "Random split, for contrast:")
    bullet(doc, f" to mimic the 8 new validation cities, fold B was rerun with 8 random cities removed from training. "
                f"On test loads touching them the model scores {cold_m:.2f}% MAPE, against {cold_b:.2f}% for the "
                "lane-median baseline.", "Cold start:")

    header = ["Model", "Fold A MAPE", "Fold B MAPE", "Fold B MAE", "Fold B within ±5%", "Fold B MAPE (all loads)"]
    order = ["Baseline: quote_signal x distance", "Baseline: equipment x distance-band median", LANE,
             "LightGBM, all raw features (naive)", "Structure only (no market part)", FINAL]
    rows = [[mm, f"{get(clean, mm, folds[0]):.2f}%", f"{get(clean, mm, folds[1]):.2f}%",
             f"${get(clean, mm, folds[1], 'MAE'):.0f}", f"{get(clean, mm, folds[1], 'within_5pct'):.1f}%",
             f"{get(allr, mm, folds[1]):.2f}%"] for mm in order]
    para(doc, "Results on clean test loads (MAPE = mean absolute percentage error; within ±5% = share of loads "
              "whose prediction is within 5% of the posted rate):", bold_lead=None)
    table(doc, header, rows, [2.3, 0.8, 0.8, 0.75, 0.85, 1.2], bold_rows=(len(rows) - 1,))
    para(doc, "On all loads, errors rise for every model alike because the ~1.4% mispriced loads cannot be predicted "
              "from any feature. The model predicts what a load should cost, not the entry errors.", size=9.5, color=INK_2)
    figure(doc, FIG / "backtest_mape.png", "Figure 4. MAPE on clean test loads by model and fold.", 6.0)

    # ---- model
    doc.add_heading("4. Why this model", level=1)
    para(doc, "The backtests showed that a rate has two separate parts, and each needs a different kind of model:")
    bullet(doc, " lane, distance, equipment and weight effects are nonlinear and interact. A LightGBM learns them well, "
                "using coordinates so that new cities are priced from their location.", "What makes one load cost more than another:")
    bullet(doc, " the daily market level must carry into Nov-Dec, which training never covers. Trees cannot extrapolate a "
                "trend, so this part is linear with three terms (log market_index, trend, quarter-end ramp). Between folds "
                f"the elasticity was {ca['log_market_index']:.2f} then {cb['log_market_index']:.2f} and the quarter-end ramp "
                f"{100 * ca['quarter_end_ramp']:.1f}% then {100 * cb['quarter_end_ramp']:.1f}%. The trend is the least certain "
                f"({100 * ca['years_since_start']:.1f}% then {100 * cb['years_since_start']:.1f}% a year).",
           "What moves every rate on a given day:")
    para(doc, "The two parts are fitted together by backfitting: trees on the target minus the market part, then the "
              "market coefficients on the target minus the trees, three rounds. The target is log(rate per mile), so effects "
              "are multiplicative (percentages) and the error is roughly constant across short and long hauls. "
              f"Final coefficients: {beta['log_market_index']:.3f} elasticity to market_index, "
              f"+{100 * beta['years_since_start']:.1f}% per year, +{100 * beta['quarter_end_ramp']:.1f}% across a "
              "quarter-end month. The model is simple and fast, and each part can be explained to a pricing team.")
    doc.add_heading("Other algorithms tested", level=2)
    para(doc, "Same folds, cleaning and test loads. \"One model\" gives the algorithm structural and market features "
              "together; \"two-part\" uses it only for the structural part, with the same linear market part.")
    av = lambda a, setup, f: alt[(alt.algorithm == a) & (alt.setup == setup) & (alt.fold == f)].MAPE.iloc[0]
    algos = ["Linear Regression", "SVR (RBF kernel)", "Random Forest", "LightGBM"]
    table(doc, ["Algorithm", "One model, fold A", "One model, fold B", "Two-part, fold A", "Two-part, fold B"],
          [[a] + [f"{av(a, setup, f):.2f}%" for setup in ("one model", "two-part") for f in folds] for a in algos],
          [1.9, 1.2, 1.2, 1.2, 1.2], bold_rows=(3,))
    para(doc, "Linear Regression is a strong simple benchmark, better than the median baselines, but it misses nonlinear "
              "effects. Random Forest and SVR come close once they use the two-part design. LightGBM is the most accurate "
              "in both folds and handles missing weights natively. Adding quote_signal to a single LightGBM raises its MAPE "
              f"from {av('LightGBM', 'one model', folds[0]):.2f}% to {av('LightGBM', 'one model + quote_signal', folds[0]):.2f}% "
              f"in fold A and from {av('LightGBM', 'one model', folds[1]):.2f}% to "
              f"{av('LightGBM', 'one model + quote_signal', folds[1]):.2f}% in fold B, which explains much of the naive "
              "model's weakness.")
    figure(doc, FIG / "daily_level.png",
           "Figure 5. Daily rate level after removing lane and load effects (grey) and the model's market part (blue). "
           "Orange is the model for Nov-Dec, driven by validation.csv's market_index.", 6.0)

    # ---- december
    doc.add_heading("5. December 2025 prediction (fixed lane)", level=1)
    para(doc, "The December inputs give only pickup, delivery, distance, equipment, weight and date. The missing model "
              "inputs were filled as follows:")
    bullet(doc, " Lexington and Fort Wayne coordinates from the training data (each city has one fixed coordinate).",
           "Coordinates:")
    bullet(doc, " for each December day, the mean market_index of that day's real loads in validation.csv. The index is "
                "market-wide, so this is that day's measured value, not a forecast.", "market_index:")
    bullet(doc, " not used by the model, so it needs no fill.", "quote_signal:")
    para(doc, f"The curve runs from ${dec['first']:,.0f} on 1 December to ${dec['last']:,.0f} on 31 December. It follows "
              "the weekly market cycle (peaks around Thursdays) and climbs with the quarter-end ramp. For context, the "
              f"{hist['n']} clean Dry Van loads on this lane in training priced at ${hist['rpm_min']:.2f}-${hist['rpm_max']:.2f} "
              f"per mile; the December forecast is ${dec['min'] / 360:.2f}-${dec['max'] / 360:.2f}, at the upper end because "
              "of the year's upward trend and the quarter-end effect.")
    figure(doc, CHART, "Figure 6. December chart generated by Spotter's score.py.", 6.5)

    # ---- limits
    doc.add_heading("6. Limitations and next steps", level=1)
    bullet(doc, " Training contains no Thanksgiving or Christmas weeks, and no holiday effect was visible around July 4, "
                "Memorial Day or Labor Day, so the model adds none. In real markets capacity tightens around these "
                "holidays; with a prior year of data I would add a holiday term.", "Holidays:")
    bullet(doc, " the trend is extrapolated only two months past the data (about +1.2%); longer horizons would need it "
                "re-estimated or damped.", "Trend:")
    bullet(doc, " if Spotter's hidden labels contain the same ~1.4% mispriced loads, they will dominate RMSE for any model. "
                "In production I would flag such quotes at entry instead of modelling them.", "Outliers:")
    bullet(doc, " prediction intervals (quantile LightGBM), monitoring of the market coefficients over time, and monthly "
                "retraining as new loads arrive.", "Next:")

    doc.add_heading("Reproducing", level=2)
    para(doc, "pip install -r requirements.txt, then run python run_all.py (explore, backtest, predict, score.py, report). "
              "See README.md in the repository.", size=9.5)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
