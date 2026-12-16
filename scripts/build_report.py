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
            c.paragraphs[0].paragraph_format.keep_with_next = row is not t.rows[-1]  # keep the table on one page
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

    # ---- TL;DR
    doc.add_heading("TL;DR", level=1)
    bullet(doc, " LightGBM for lane, distance, equipment and weight, plus a linear market part "
                "(market_index, trend, quarter-end ramp) so it can extrapolate into Nov-Dec.", "Model:")
    bullet(doc, f" time-based. Trained on Jan-Aug, tested on Sep-Oct: {get(clean, FINAL, folds[1]):.2f}% MAPE, "
                f"{get(clean, FINAL, folds[1], 'within_5pct'):.1f}% of loads within ±5% "
                f"(lane-median baseline: {get(clean, LANE, folds[1]):.2f}%).", "Validation:")
    bullet(doc, f" fixed negative weights and missing market_index; removed {bt['outliers_total']} mispriced loads "
                f"({bt['outlier_rate_pct']:.1f}%) from training.", "Data:")
    bullet(doc, " quote_signal copies the rate in some months and mirrors it in others, so it is not used.", "Trap:")
    bullet(doc, f" Lexington to Fort Wayne, Dry Van: ${dec['first']:,.0f} on 1 Dec to ${dec['last']:,.0f} on 31 Dec, "
                "peaking on Thursdays.", "December:")

    # ---- data
    doc.add_heading("1. Key findings", level=1)
    para(doc, f"{eda['train_rows']:,} labelled loads (Jan-Oct 2025); {eda['validation_rows']:,} to predict (Nov-Dec).")
    bullet(doc, f" distance correlates {eda['corr_distance_vs_rate']:.2f} with rate. Per mile: Reefer "
                f"${eda['rpm_median_by_equipment']['Reefer']:.2f} > Flatbed ${eda['rpm_median_by_equipment']['Flatbed']:.2f} "
                f"> Dry Van ${eda['rpm_median_by_equipment']['Dry Van']:.2f}; short hauls cost more per mile.",
           "Distance and equipment drive price:")
    bullet(doc, " one value per day for the whole market, with a weekly cycle (peak mid-week).", "market_index:")
    bullet(doc, " rates climb about 4% through each quarter-end month and reset; slow upward trend all year.",
           "Quarter-end ramp:")
    bullet(doc, f" {len(eda['validation_cities_not_in_train'])} validation cities are not in training, so the model "
                "uses coordinates, not city IDs.", "New cities:")
    bullet(doc, f" correlation with rate per mile is {quote[[1, 2, 3, 6, 9]].min():+.2f} or higher in Jan/Feb/Mar/Jun/Sep, "
                f"{quote[[4, 5, 7, 10]].max():+.2f} or lower in Apr/May/Jul/Oct, and about zero in Aug, Nov and Dec. "
                "A model using it would look great in tests and fail on Nov-Dec.", "quote_signal is a trap:")
    figure(doc, FIG / "quote_signal_by_month.png",
           "Figure 1. quote_signal vs rate per mile, by month. *Nov-Dec compared with the model's predictions.", 5.0)

    # ---- data quality
    doc.add_heading("2. Data-quality issues and fixes", level=1)
    tq, vq = q.loc["train_test"], q.loc["validation"]
    table(doc, ["Issue", "Train", "Valid.", "Fix"], [
        ["Negative weight", int(tq.weight_negative), int(vq.weight_negative),
         "Sign error: use |weight| (prices match positive loads)."],
        ["Missing weight", int(tq.weight_missing), int(vq.weight_missing), "Left missing; LightGBM handles it."],
        ["Missing market_index", int(tq.market_index_missing), int(vq.market_index_missing), "That day's mean."],
        ["Mispriced loads (<0.7x or >1.4x expected)", bt["outliers_total"], "n/a",
         "Found by a robust (Huber) first fit; removed from training."],
        ["Duplicate load IDs", int(tq.duplicate_ids), int(vq.duplicate_ids), "None."],
    ], [2.2, 0.55, 0.55, 3.4])
    figure(doc, FIG / "outlier_ratio.png",
           "Figure 2. Posted rate / expected rate. Real loads peak at 1; the side clusters are pricing errors.", 5.0)

    # ---- validation
    doc.add_heading("3. Train/test split and validation", level=1)
    para(doc, "The loads to predict come after the labelled data, so every test is \"train on the past, predict the "
              "next two months\":")
    bullet(doc, " train Jan-Jun, test Jul-Aug.", "Fold A:")
    bullet(doc, " train Jan-Aug, test Sep-Oct (closest to the real task).", "Fold B:")
    bullet(doc, f" {rand:.2f}% MAPE, better than both folds, because it tests on weeks the model has seen. "
                "It overstates accuracy, so it was not used.", "Random 80/20 (contrast only):")
    bullet(doc, f" 8 random cities hidden from training: {cold_m:.2f}% MAPE vs {cold_b:.2f}% for the lane median.",
           "Cold start:")
    order = ["Baseline: quote_signal x distance", LANE, "LightGBM, all raw features (naive)",
             "Structure only (no market part)", FINAL]
    rows = [[mm,
             f"{get(clean, mm, folds[0]):.2f}%", f"{get(clean, mm, folds[1]):.2f}%",
             f"{get(clean, mm, folds[1], 'within_5pct'):.1f}%"] for mm in order]
    table(doc, ["Model", "Fold A MAPE", "Fold B MAPE", "Fold B within ±5%"], rows,
          [3.0, 1.1, 1.1, 1.4], bold_rows=(len(rows) - 1,))
    para(doc, "Clean test loads. Settings were chosen on Jan-Oct, so scores may be slightly optimistic.",
         size=9, color=INK_2)

    # ---- model
    doc.add_heading("4. Why this model", level=1)
    bullet(doc, " lane, distance, equipment and weight effects are nonlinear, so LightGBM learns them.",
           "Load differences:")
    bullet(doc, " trees cannot extrapolate past October, so the market part is linear: "
                f"{beta['log_market_index']:.3f} elasticity to market_index, +{100 * beta['years_since_start']:.1f}%/year trend, "
                f"+{100 * beta['quarter_end_ramp']:.1f}% quarter-end ramp.", "Market level:")
    bullet(doc, " target is log(rate per mile); the two parts are fitted together by backfitting.", "Fit:")
    av = lambda a, setup, f: alt[(alt.algorithm == a) & (alt.setup == setup) & (alt.fold == f)].MAPE.iloc[0]
    algos = ["Linear Regression", "SVR (RBF kernel)", "Random Forest", "LightGBM"]
    table(doc, ["Algorithm (fold B MAPE)", "One model", "Two-part"],
          [[a, f"{av(a, 'one model', folds[1]):.2f}%", f"{av(a, 'two-part', folds[1]):.2f}%"] for a in algos],
          [2.6, 1.3, 1.3], bold_rows=(3,))
    para(doc, "LightGBM is best in both folds. The two-part design helps SVR, Random Forest and LightGBM; Linear Regression is already linear.", size=9, color=INK_2)

    # ---- december
    doc.add_heading("5. December 2025 prediction", level=1)
    bullet(doc, " Lexington and Fort Wayne coordinates from the training data.", "Coordinates:")
    bullet(doc, " each day's mean from validation.csv (measured, not forecast).", "market_index:")
    para(doc, f"${dec['first']:,.0f} on 1 Dec to ${dec['last']:,.0f} on 31 Dec: weekly cycle plus the quarter-end ramp.")
    figure(doc, CHART, "Figure 3. December chart from Spotter's score.py.", 6.3)

    # ---- limits
    doc.add_heading("6. Limitations", level=1)
    bullet(doc, " no Thanksgiving or Christmas in training, so no holiday effect.", "Holidays:")
    bullet(doc, " the yearly trend is the least stable coefficient between folds.", "Trend:")
    bullet(doc, " mispriced loads in the hidden labels will raise any model's error.", "Outliers:")
    para(doc, "Reproduce: pip install -r requirements.txt, then python run_all.py (see README).", size=9, color=INK_2)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
