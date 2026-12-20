# KopiKita Café Chain – Daily Sales Forecasting

An end-to-end data science project in Python, built to run in **Visual Studio Code**.
It generates a realistic but messy dataset, cleans it, explores it, fits statistical models,
forecasts the next 90 days with prediction intervals, and writes a PDF report.

> **Business question:** How much revenue will our 3-outlet café chain make over the next
> three months, and what drives daily sales?

## Project structure

```
kopikita-sales-forecast/
├── run_all.py                  # runs the whole pipeline
├── requirements.txt
├── .vscode/                    # interpreter + run configurations
├── src/
│   ├── config.py               # paths, Malaysian holiday calendar, chart style
│   ├── 01_generate_data.py     # synthetic POS data + injected data-quality issues
│   ├── 02_clean_data.py        # cleaning pipeline with an audit log
│   ├── 03_eda.py               # charts, t-tests, ADF stationarity test
│   ├── 04_modeling.py          # 4 models, back-test, Monte Carlo forecast
│   └── 05_build_report.py      # builds the PDF with reportlab
├── data/
│   ├── raw/                    # messy input
│   └── processed/              # clean outlet-level and chain-level tables
├── outputs/
│   ├── figures/                # PNG charts
│   └── tables/                 # CSV/JSON results (metrics, forecast, drivers)
└── reports/
    └── KopiKita_Sales_Forecast_Report.pdf
```

## Quick start (VS Code)

1. Unzip the project and open the folder in VS Code (**File → Open Folder**).
2. Install the **Python** and **Jupyter** extensions from Microsoft if you don't have them.
3. Open a terminal (**Ctrl + `**) and create a virtual environment:

   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

4. Select the interpreter: **Ctrl+Shift+P → Python: Select Interpreter → .venv**.
   (On Windows, if VS Code doesn't pick it up, choose `.venv\Scripts\python.exe`.)
5. Run everything:

   ```bash
   python run_all.py
   ```

   or press **F5** and choose **Run full pipeline**. The whole run takes about 20–30 seconds.

### Step through the analysis interactively

Every script is split into cells with `# %%` markers. Open any file in `src/` and click
**Run Cell** above a cell (or press **Shift+Enter**). VS Code runs it in the Interactive
Window so you can inspect DataFrames and charts as you go, just like a notebook.
Run the steps in order (01 → 05), since each one reads the previous step's output.

## Methods

| Stage | What's done |
|---|---|
| Data | 3 outlets × 1,430 days. Revenue is driven by trend, weekday, Ramadan, Hari Raya, public holidays, payday promos, rain and temperature, plus AR(1) noise |
| Cleaning | Mixed date formats, outlet-name variants, "RM 1,234.50" strings, °F→°C, duplicates, missing days, negative values, ×10 typos (robust weekday-median rule), closure flags, imputation |
| EDA | Trend, weekday and outlet charts; Welch t-tests for events; Augmented Dickey-Fuller test |
| Models | Seasonal naive · Holt-Winters · OLS multiple regression · **Regression with AR errors** (SARIMAX, AR order chosen by BIC) |
| Validation | 90-day hold-out back-test using only information known in advance (planned promos, calendar, climatological weather). Scored with MAE, RMSE, MAPE and 95% interval coverage |
| Forecast | 2,000 Monte Carlo futures with resampled weather and simulated AR noise give daily and monthly 95% intervals |

The model is fitted on log revenue: `ln(Revenue) = trend + weekday + Fourier seasonality +
events + weather + u`, with `u_t = φ·u_(t−1) + ε_t`. Each coefficient therefore reads as a
**percentage effect**. Because the data is synthetic, the report also compares the estimated
effects with the true values used to generate the data.

## Adapting it to real data

Replace `data/raw/kopikita_daily_sales_raw.csv` with your own export (same columns) and
skip step 01. Then update the holiday dates and promo calendar in `src/config.py`.
The rest of the pipeline runs unchanged.
