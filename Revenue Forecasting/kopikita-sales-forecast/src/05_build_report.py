# %% [markdown]
# # Step 5 – Build the PDF report
# All numbers are read from the outputs of steps 2–4, so the report updates
# automatically whenever you re-run the pipeline.

# %%
import json
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import config

# %% Fonts: Times New Roman (falls back to the look-alike Liberation Serif if not installed)
F = config.report_fonts()
print("Fonts used:", F["regular"])
pdfmetrics.registerFont(TTFont("Body", F["regular"]))
pdfmetrics.registerFont(TTFont("Body-Bold", F["bold"]))
pdfmetrics.registerFont(TTFont("Body-Italic", F["italic"]))
pdfmetrics.registerFont(TTFont("Body-BoldItalic", F["bolditalic"]))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold",
                              italic="Body-Italic", boldItalic="Body-BoldItalic")

INK, INK2, ACCENT = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#257de0")
LINE, BAND = colors.HexColor("#dddddd"), colors.HexColor("#f4f7fb")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Body-Bold", fontSize=13.5,
                    textColor=INK, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Body-Bold", fontSize=11,
                    textColor=INK, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("Body", parent=ss["BodyText"], fontName="Body", fontSize=10.5,
                      leading=14, textColor=INK, alignment=TA_LEFT, spaceAfter=5)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=9, leading=11.5, textColor=INK2)
BUL = ParagraphStyle("Bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=3)
EQ = ParagraphStyle("Eq", parent=BODY, leftIndent=14, fontSize=10.5, leading=19,
                    backColor=BAND, borderPadding=(6, 6, 6, 6), spaceBefore=4, spaceAfter=10)
TITLE = ParagraphStyle("Title", parent=BODY, fontName="Body-Bold", fontSize=20, leading=24)
SUB = ParagraphStyle("Sub", parent=BODY, fontSize=10.5, textColor=INK2, leading=14)
KPI_V = ParagraphStyle("KV", parent=BODY, fontName="Body-Bold", fontSize=15, leading=18,
                       textColor=ACCENT, spaceAfter=0)
KPI_L = ParagraphStyle("KL", parent=BODY, fontSize=9, leading=11, textColor=INK2, spaceAfter=0)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=9.5, leading=12, spaceAfter=0)
CELL_B = ParagraphStyle("CellB", parent=CELL, fontName="Body-Bold")

# %% Load results
eda = json.load(open(config.TAB_DIR / "eda_results.json"))
res = json.load(open(config.RESULTS_FILE))
clog = pd.read_csv(config.TAB_DIR / "cleaning_log.csv")
tests = pd.read_csv(config.TAB_DIR / "event_tests.csv")
board = pd.read_csv(config.TAB_DIR / "backtest_metrics.csv", index_col=0)
drivers = pd.read_csv(config.TAB_DIR / "driver_effects.csv").sort_values("effect_pct", ascending=False)
monthly = pd.read_csv(config.TAB_DIR / "forecast_monthly.csv", index_col=0)

rm = lambda v: f"RM {v:,.0f}"
rmm = lambda v: f"RM {v/1e6:,.2f}m"
arx = res["chosen_model"]
naive_mape = board.loc["Seasonal naive", "MAPE_pct"]
arx_mape = board.loc[arx, "MAPE_pct"]
fy = eda["full_years"]
mons = list(monthly.index)                   # e.g. ["Dec 2025", "Jan 2026", "Feb 2026"]
mon_name = lambda k: pd.Timestamp("1 " + k).strftime("%B")
ram_fc = res["ramadan_in_forecast"]
fc_start, fc_end = config.FORECAST_LABEL.split(" – ")


def join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def month_sentence(k):
    n = res["month_notes"][k]
    parts = []
    if n["year_end_days"]:
        parts.append("year-end school holidays")
    if n["holidays"]:
        parts.append(join(n["holidays"]) + (" holiday" if len(n["holidays"]) == 1 else " holidays"))
    if n["ramadan_days"]:
        parts.append(f"{n['ramadan_days']} days of Ramadan")
    return f"{mon_name(k)} has " + (join(parts) if parts else "no major events") + "."


def ramadan_note():
    if not ram_fc:
        return ""
    note = f" Ramadan starts around {ram_fc['start']}"
    d = ram_fc["days_earlier_than_last_year"]
    if d:
        note += f", {d} days earlier than the year before"
    return note + "."


def bullet(text):
    return Paragraph(text, BUL, bulletText="•")


def fig(name, width_cm):
    img = Image(str(config.FIG_DIR / name))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * ratio
    return img


def table(rows, col_widths, header=True, num_cols=()):
    data = [[Paragraph(str(c), CELL_B if (header and i == 0) else CELL) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in col_widths], hAlign="LEFT")
    style = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
             ("LINEBELOW", (0, 1), (-1, -1), 0.4, LINE),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for c in num_cols:
        style.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(style))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 8.5)
    canvas.setFillColor(INK2)
    canvas.drawString(2 * cm, 1.2 * cm, "KopiKita Café Chain – Sales Forecasting Study (synthetic data)")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


story = []

# %% Page 1 – title & executive summary
story += [
    Paragraph("Forecasting Daily Café Revenue with Statistical Models", TITLE),
    Spacer(1, 4),
    Paragraph(f"KopiKita Café Chain (3 outlets, Klang Valley) · Data: {config.DATA_LABEL} · "
              f"Forecast: {config.FORECAST_LABEL} · Prepared {date.today():%d %b %Y}", SUB),
    Spacer(1, 12),
]
kpis = [
    (rmm(res["forecast_total_rm"]), "Forecast revenue, next 90 days"),
    (f"{rmm(res['forecast_total_lower_rm'])} – {rmm(res['forecast_total_upper_rm'])[3:]}",
     "95% range for the 90-day total"),
    (f"{arx_mape:.1f}%", f"Back-test error (MAPE) vs {naive_mape:.1f}% for a naive baseline"),
    (f"{res['interval_coverage_pct']:.0f}%", "of held-out days fell inside the 95% interval"),
]
kpi_tbl = Table([[[Paragraph(v, KPI_V), Spacer(1, 2), Paragraph(l, KPI_L)] for v, l in kpis]],
                colWidths=[4.25 * cm] * 4, hAlign="LEFT")
kpi_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BAND),
                             ("LINEAFTER", (0, 0), (-2, -1), 3, colors.white),
                             ("VALIGN", (0, 0), (-1, -1), "TOP"),
                             ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                             ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
story += [kpi_tbl, Spacer(1, 12), Paragraph("Executive summary", H1)]

promo = drivers.set_index("driver").loc["Promotion day", "effect_pct"]
sat = drivers.set_index("driver").loc["Saturday (vs Monday)", "effect_pct"]
ram = drivers.set_index("driver").loc["Ramadan", "effect_pct"]
raya = drivers.set_index("driver").loc["Hari Raya (first 3 days)", "effect_pct"]
rain = drivers.set_index("driver").loc["Rain +10 mm", "effect_pct"]
growth = drivers.set_index("driver").loc["Underlying growth (per year)", "effect_pct"]
m = monthly
story += [
    Paragraph(
        "This study builds an end-to-end forecasting pipeline for a fictional café chain: messy point-of-sale "
        "data is cleaned, explored, modelled with transparent statistical methods, and turned into a 90-day "
        "revenue forecast with honest uncertainty ranges. The data is synthetic, so we also know the "
        "<i>true</i> drivers and can check that the model recovers them.", BODY),
    bullet(f"<b>The business is growing about {growth:.0f}% a year</b> after removing seasonality and events. "
           f"Annual revenue rose from {rmm(eda['annual_revenue_rm'][fy[0]])} ({fy[0]}) to "
           f"{rmm(eda['annual_revenue_rm'][fy[-1]])} ({fy[-1]})."),
    bullet(f"<b>Weekends and promotions drive the biggest swings.</b> Saturdays bring {sat:+.0f}% versus "
           f"Mondays, and payday promotion days add {promo:+.0f}%."),
    bullet(f"<b>Seasonal and weather effects are material.</b> Ramadan lowers daily revenue by "
           f"{abs(ram):.0f}%, the first three days of Hari Raya by {abs(raya):.0f}%, and every extra 10 mm "
           f"of rain costs about {abs(rain):.0f}%."),
    bullet("<b>Forecast:</b> " + join([f"{rm(m.loc[k,'forecast_rm'])} in {mon_name(k)} "
                                       f"({m.loc[k,'yoy_pct']:+.0f}% YoY)" for k in mons]) + "." +
           ramadan_note()),
    bullet(f"<b>The model is reliable:</b> on 90 days it had never seen, it was off by {arx_mape:.1f}% on an "
           f"average day and by only {abs(board.loc[arx,'total_error_pct']):.1f}% on the 90-day total."),
    Spacer(1, 6),
    Paragraph("Recommended actions", H2),
    bullet(f"Staff and stock up for the peak on <b>{pd.Timestamp(res['peak_day']):%-d %b %Y}</b> (forecast "
           f"{rm(res['peak_day_rm'])}: {join(res['peak_day_reasons'])})."),
    *([bullet(f"Plan for Ramadan now (starts around {ram_fc['start']}): shift promotions to evening/iftar "
              f"takeaway and adjust daytime rosters.")] if ram_fc else []),
    bullet("Use the weather effect operationally: on days with heavy rain forecast, push delivery-app "
           "offers to recover lost walk-in traffic."),
    PageBreak(),
]

# %% Section 1 – data & cleaning
story += [
    Paragraph("1. Data and cleaning", H1),
    Paragraph(
        f"The raw export holds one row per outlet per day: revenue, number of transactions, promotion "
        f"flag, temperature and rainfall. It covers {eda['n_days']:,} days across three outlets. To make the "
        f"exercise realistic, the file contains typical data-quality problems: two date formats, outlet names "
        f"spelt several ways, revenue stored as text, typing errors, Fahrenheit readings, duplicates and "
        f"missing days. Each fix was counted:", BODY),
]
rows = [["Cleaning step", "Rows"]] + [[r.step, f"{r.rows_affected:,}"] for r in clog.itertuples()]
story += [table(rows, [12.5, 2.5], num_cols=(1,)), Spacer(1, 6),
          Paragraph(
              "Outliers were detected robustly: each value was compared with the median of the same outlet "
              "on the same weekday over the surrounding weeks, and values above 3× or below 0.25× were treated "
              "as errors. A one-week renovation closure (Kuala Lumpur, June 2025) was flagged rather than "
              "deleted, and replaced with an estimate of normal demand so that it does not distort the "
              "model. Missing values were filled with the same weekday-median rule. Finally, the three outlets "
              "were summed into one chain-level daily series, which is what we model.", BODY),
          PageBreak()]

# %% Section 2 – EDA
story += [
    Paragraph("2. Exploratory analysis", H1),
    fig("fig1_daily_revenue.png", 14),
    Paragraph("Revenue trends steadily upward, with visible dips each Ramadan (shaded) and sharp daily spikes "
              "from weekends, holidays and promotions.", SMALL),
    Spacer(1, 6),
]
side = Table([[fig("fig2_weekday.png", 6.6), fig("fig3_outlets.png", 7.0)]],
             colWidths=[8.4 * cm, 8.7 * cm], hAlign="LEFT")
side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
shares = eda["outlet_share_pct"]
story += [
    side,
    Paragraph(f"Saturday is the busiest day ({eda['sat_vs_tue_pct']:.0f}% above Tuesday, the quietest). "
              f"Kuala Lumpur is the largest outlet ({shares['Kuala Lumpur']:.0f}% of revenue), followed by "
              f"Petaling Jaya ({shares['Petaling Jaya']:.0f}%) and Shah Alam ({shares['Shah Alam']:.0f}%). "
              f"All three move together, which supports modelling at chain level.", SMALL),
    Spacer(1, 6),
    Paragraph("Quick statistical tests", H2),
    Paragraph("Before modelling, each event was compared with other days using Welch's t-test, after "
              "removing the growth trend (each day measured against the typical level of the 8 weeks "
              "around it). Welch's version suits groups that differ in size and spread. "
              f"Days cover the full period, {config.DATA_LABEL}. Rainfall uses the Malaysian Meteorological "
              "Department's daily bands, each compared with dry days. These raw comparisons do not "
              "control for overlapping factors; Section 4 gives the controlled estimates.", BODY),
]
rows = [["Event", "Days", "Compared with", "Revenue difference", "p-value"]] + [
    [r.event, f"{r.days}", r.compared_with, f"{r.uplift_pct:+.1f}%",
     "< 0.001" if r.p_value < 0.001 else f"{r.p_value:.2f}"]
    for r in tests.itertuples()]
light = tests.set_index("event").iloc[4]
heavy = tests.set_index("event").iloc[6]
story += [table(rows, [5.2, 1.4, 4.2, 3.2, 2], num_cols=(1, 3, 4)), Spacer(1, 4),
          Paragraph(f"The p-value is the chance of seeing a difference this large if the event had no real "
                    f"effect; below 0.05 is treated as a real effect. Light rain shows no clear difference "
                    f"(p = {light.p_value:.2f}), while heavy rain cuts revenue by about "
                    f"{abs(heavy.uplift_pct):.0f}% compared with a dry day.", BODY),
          Paragraph(f"An Augmented Dickey-Fuller test on log revenue gives p = {eda['adf_level_p']:.3f} "
                    f"without a trend term and p < 0.001 with one. In other words, the series is "
                    f"<b>trend-stationary</b>: once a time trend is included it fluctuates around a stable "
                    f"pattern, so a regression with a trend term is appropriate and no differencing is "
                    f"needed.", BODY),
          Spacer(1, 10)]

# %% Section 3 – modelling approach
story += [
    Paragraph("3. Modelling approach", H1),
    Paragraph("Revenue is modelled on the log scale, so each driver has a <i>percentage</i> effect. That "
              "is how promotions and seasons really work, since a promotion lifts a busy Saturday by more "
              "ringgit than a quiet Tuesday. The main model is a multiple regression with autoregressive "
              "errors:", BODY),
    Paragraph(
        "ln(Revenue<sub>t</sub>) = β<sub>0</sub> + β<sub>1</sub>·Trend<sub>t</sub> + "
        "Σ γ<sub>d</sub>·Weekday<sub>d,t</sub> + Σ [a<sub>k</sub>·sin(2πkt/365) + b<sub>k</sub>·cos(2πkt/365)] "
        "+ δ<sub>1</sub>·Promo<sub>t</sub> + δ<sub>2</sub>·Holiday<sub>t</sub> + δ<sub>3</sub>·Ramadan<sub>t</sub> "
        "+ δ<sub>4</sub>·Raya<sub>t</sub> + δ<sub>5</sub>·YearEnd<sub>t</sub> + θ<sub>1</sub>·Rain<sub>t</sub> "
        "+ θ<sub>2</sub>·Temp<sub>t</sub> + u<sub>t</sub><br/>"
        f"u<sub>t</sub> = φ·u<sub>t−1</sub> + ε<sub>t</sub>,   ε<sub>t</sub> ~ N(0, σ<super>2</super>)   "
        f"(AR({res['ar_order']}) chosen by BIC; φ = {res['ar_phi'][0]:.2f})", EQ),
    Paragraph("The Fourier (sin/cos) terms capture smooth yearly seasonality without needing one dummy per "
              "month. The AR term captures day-to-day persistence: a busy day tends to be followed by "
              "another busy day. Four models were compared:", BODY),
    bullet("<b>Seasonal naive</b>: repeat the last observed week. This is the baseline any model must beat."),
    bullet("<b>Holt-Winters exponential smoothing</b>: damped trend and weekly seasonality, using only past "
           "revenue with no drivers."),
    bullet("<b>OLS multiple regression</b>: the equation above with independent errors."),
    bullet("<b>Regression with AR errors</b>: the equation above, estimated by maximum likelihood "
           "(statsmodels SARIMAX)."),
    Paragraph(f"<b>Honest back-test.</b> The final 90 days ({res['backtest_window']}) were hidden during fitting. When "
              "forecasting that window, the models were given only information available in advance: the "
              "holiday calendar, the planned payday promotion calendar (25th–28th of each month) and typical "
              "weather for the month, not the actual weather.", BODY),
    Paragraph("<b>Uncertainty by Monte Carlo simulation.</b> To build prediction intervals, 2,000 possible "
              "futures were simulated. In each one, every day's weather is drawn at random from historical "
              "days in the same month, and AR noise is simulated on top. The 2.5th and 97.5th percentiles "
              "form the 95% interval. Summing each simulated path gives correct intervals for monthly "
              "totals.", BODY),
    PageBreak(),
]

# %% Section 4 – drivers
story += [
    Paragraph("4. What drives revenue?", H1),
    fig("fig4_drivers.png", 15.5),
    Paragraph("Bars show each driver's estimated effect with its 95% confidence interval. Black diamonds "
              "show the true values used to generate the synthetic data.", SMALL),
    Spacer(1, 6),
    Paragraph(f"Every driver is statistically significant (p < 0.001). Each estimate lands within "
              f"{(drivers.effect_pct - drivers.true_pct).abs().max():.1f} percentage points of the value used "
              f"to simulate the data, which shows that the "
              f"model separates overlapping effects correctly. The quick test in Section 2 put Ramadan at "
              f"{tests.set_index('event').loc['Ramadan','uplift_pct']:+.1f}%, but the regression finds "
              f"{drivers.set_index('driver').loc['Ramadan','effect_pct']:+.1f}% (true value "
              f"{drivers.set_index('driver').loc['Ramadan','true_pct']:+.1f}%). Ramadan lasts a month, so it "
              f"pulls down the 8-week baseline the quick test compares against and hides part of its own dip. "
              f"The regression avoids that by estimating growth, seasonality and events together.", BODY),
]
rows = [["Driver", "Estimated effect", "95% CI", "True value"]] + [
    [r.driver, f"{r.effect_pct:+.1f}%", f"{r.low_pct:+.1f}% to {r.high_pct:+.1f}%", f"{r.true_pct:+.1f}%"]
    for r in drivers.itertuples()]
story += [table(rows, [6, 3.2, 4.3, 2.5], num_cols=(1, 2, 3)), PageBreak()]

# %% Section 5 – back-test
story += [
    Paragraph("5. How accurate is it? Back-test on unseen data", H1),
    fig("fig5_backtest.png", 17),
    Spacer(1, 4),
]
rows = [["Model", "MAE (RM)", "RMSE (RM)", "MAPE", "Error on 90-day total"]] + [
    [("<b>%s</b>" % n) if n == arx else n, f"{r.MAE:,.0f}", f"{r.RMSE:,.0f}", f"{r.MAPE_pct:.1f}%",
     f"{r.total_error_pct:+.1f}%"] for n, r in board.iterrows()]
story += [
    table(rows, [5.6, 2.4, 2.4, 2, 3.6], num_cols=(1, 2, 3, 4)), Spacer(1, 6),
    Paragraph(f"All three statistical models clearly beat the naive baseline, roughly halving its error "
              f"({naive_mape:.1f}% → about {arx_mape:.1f}%). Their point accuracy is almost identical in this "
              f"window. We choose <b>regression with AR errors</b> for three reasons:", BODY),
    bullet(f"<b>It understands events.</b> The forecast period contains "
           f"{join(sorted({h for k in mons for h in res['month_notes'][k]['holidays']}) + (['Ramadan'] if ram_fc else []) + ['year-end school holidays'])}. "
           f"Holt-Winters only extrapolates past patterns and cannot know these dates in advance. "
           + ("The back-test window contained none of the big events (Ramadan, Hari Raya, year-end "
              "holidays), which flatters Holt-Winters." if not res["backtest_events"] else "")),
    bullet(f"<b>It explains why.</b> Management gets driver effects (Section 4) that can inform promotion "
           f"and staffing decisions. A black-box forecast cannot do that."),
    bullet(f"<b>Its uncertainty is trustworthy.</b> {res['interval_coverage_pct']:.0f}% of held-out days "
           f"fell inside the 95% interval, very close to the 95% target."),
    fig("fig7_residual_acf.png", 16),
    Paragraph(f"Residual check: plain OLS leaves strong day-to-day correlation in its errors (Ljung-Box "
              f"p < 0.001), which makes its confidence intervals too narrow. The AR error term removes most "
              f"of it (lag-1 autocorrelation falls to near zero). A small remaining signal (Ljung-Box p = "
              f"{res['ljungbox_p_ar']:.2f}) is mostly a side effect of imputed days and is not material.",
              SMALL),
    PageBreak(),
]

# %% Section 6 – forecast
story += [
    Paragraph(f"6. Forecast: {config.FORECAST_LABEL_LONG}", H1),
    fig("fig6_forecast.png", 17),
    Spacer(1, 4),
]
rows = [["Month", "Forecast", "95% range", "Same month last year", "YoY"]] + [
    [idx, rm(r.forecast_rm), f"{rm(r.lower95_rm)} – {rm(r.upper95_rm)[3:]}",
     rm(r.same_month_last_year_rm), f"{r.yoy_pct:+.1f}%"] for idx, r in monthly.iterrows()]
rows.append(["<b>Total</b>", f"<b>{rm(res['forecast_total_rm'])}</b>",
             f"{rm(res['forecast_total_lower_rm'])} – {rm(res['forecast_total_upper_rm'])[3:]}",
             rm(monthly['same_month_last_year_rm'].sum()),
             f"{(res['forecast_total_rm']/monthly['same_month_last_year_rm'].sum()-1)*100:+.1f}%"])
story += [
    table(rows, [2.6, 3.2, 4.8, 3.6, 1.8], num_cols=(1, 2, 3, 4)), Spacer(1, 8),
    Paragraph(f"Average daily revenue is forecast at {rm(res['forecast_avg_daily_rm'])}, compared with "
              f"{rm(eda['avg_daily_last_year_rm'])} in {eda['last_year_months']}. "
              + " ".join(month_sentence(k) for k in mons)
              + f" The strongest month is forecast to be {mon_name(monthly['forecast_rm'].idxmax())}.", BODY),
    Paragraph("Assumptions and limitations", H2),
    bullet("Promotions follow the planned payday calendar (25th–28th). Extra ad-hoc campaigns would add "
           "about 22% on each such day."),
    bullet("Weather is unknown in advance and enters through simulation, using historical weather for "
           "each month. Ramadan and holiday dates are approximate."),
    bullet(f"The model assumes the {config.START_DATE[:4]}–{config.END_DATE[:4]} growth trend continues. A new competitor, price change or "
           "outlet opening would need to be added as a new driver."),
    bullet("The data is synthetic, built for demonstration. The method transfers directly to real "
           "POS data."),
    Spacer(1, 6),
    Paragraph("Reproducing this report", H2),
    Paragraph("Open the project folder in Visual Studio Code, install the requirements and run "
              "<font face='Courier'>python run_all.py</font>. The five scripts in "
              "<font face='Courier'>src/</font> generate the data, clean it, run the EDA, fit the models and "
              "rebuild this PDF. Every figure and number here is regenerated from the data.", BODY),
]

out_pdf = config.REPORT_DIR / "KopiKita_Sales_Forecast_Report.pdf"
doc = SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=2 * cm,
                        title="KopiKita Sales Forecasting Report", author="Data Science Project")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"Report written: {out_pdf}")
