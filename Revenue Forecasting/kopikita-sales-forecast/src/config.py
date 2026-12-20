"""
Central configuration: paths, calendar of events, and chart styling.
Every script imports from here so paths work no matter where VS Code runs it from.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"
REPORT_DIR = ROOT / "reports"
for d in (RAW_DIR, PROC_DIR, FIG_DIR, TAB_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

RAW_FILE = RAW_DIR / "kopikita_daily_sales_raw.csv"
CLEAN_OUTLET_FILE = PROC_DIR / "outlet_daily_clean.csv"
CHAIN_FILE = PROC_DIR / "chain_daily_model_ready.csv"
RESULTS_FILE = TAB_DIR / "model_results.json"

# ----------------------------------------------------------------------------
# Project settings
# ----------------------------------------------------------------------------
SEED = 42
START_DATE = "2022-01-01"
END_DATE = "2025-11-30"          # last day of "actual" data
HOLDOUT_DAYS = 90                # back-test window
FORECAST_DAYS = 90               # Dec 2025 - Feb 2026
OUTLETS = ["Shah Alam", "Petaling Jaya", "Kuala Lumpur"]

# ----------------------------------------------------------------------------
# Malaysian calendar (approximate dates, for illustration only)
# ----------------------------------------------------------------------------
RAMADAN = [
    ("2022-04-03", "2022-05-01"),
    ("2023-03-23", "2023-04-21"),
    ("2024-03-12", "2024-04-09"),
    ("2025-03-02", "2025-03-30"),
    ("2026-02-19", "2026-03-19"),
    ("2027-02-08", "2027-03-09"),
]
HARI_RAYA = [  # Aidilfitri – many customers balik kampung, city outlets go quiet
    "2022-05-02", "2022-05-03", "2022-05-04",
    "2023-04-22", "2023-04-23", "2023-04-24",
    "2024-04-10", "2024-04-11", "2024-04-12",
    "2025-03-31", "2025-04-01", "2025-04-02",
    "2026-03-20", "2026-03-21", "2026-03-22",
    "2027-03-10", "2027-03-11", "2027-03-12",
]
HOLIDAY_NAMES = {
    "2022-01-01": "New Year", "2022-01-18": "Thaipusam", "2022-02-01": "CNY", "2022-02-02": "CNY",
    "2022-05-01": "Labour Day", "2022-07-10": "Hari Raya Haji", "2022-08-31": "Merdeka",
    "2022-09-16": "Malaysia Day", "2022-10-24": "Deepavali", "2022-12-25": "Christmas",
    "2023-01-01": "New Year", "2023-02-05": "Thaipusam", "2023-01-22": "CNY", "2023-01-23": "CNY",
    "2023-05-01": "Labour Day", "2023-06-29": "Hari Raya Haji", "2023-08-31": "Merdeka",
    "2023-09-16": "Malaysia Day", "2023-11-12": "Deepavali", "2023-12-25": "Christmas",
    "2024-01-01": "New Year", "2024-01-25": "Thaipusam", "2024-02-10": "CNY", "2024-02-11": "CNY",
    "2024-05-01": "Labour Day", "2024-06-17": "Hari Raya Haji", "2024-08-31": "Merdeka",
    "2024-09-16": "Malaysia Day", "2024-10-31": "Deepavali", "2024-12-25": "Christmas",
    "2025-01-01": "New Year", "2025-02-11": "Thaipusam", "2025-01-29": "CNY", "2025-01-30": "CNY",
    "2025-05-01": "Labour Day", "2025-06-07": "Hari Raya Haji", "2025-08-31": "Merdeka",
    "2025-09-16": "Malaysia Day", "2025-10-20": "Deepavali", "2025-12-25": "Christmas",
    "2026-01-01": "New Year", "2026-02-01": "Thaipusam", "2026-02-17": "CNY", "2026-02-18": "CNY",
    "2026-05-01": "Labour Day", "2026-05-27": "Hari Raya Haji", "2026-08-31": "Merdeka",
    "2026-09-16": "Malaysia Day", "2026-11-08": "Deepavali", "2026-12-25": "Christmas",
}
PUBLIC_HOLIDAYS = list(HOLIDAY_NAMES)

# Handy labels derived from the settings above (used in chart titles and the report)
_s, _e = pd.Timestamp(START_DATE), pd.Timestamp(END_DATE)
_fs = _e + pd.Timedelta(days=1)
_fe = _e + pd.Timedelta(days=FORECAST_DAYS)
DATA_LABEL = f"{_s:%b %Y} – {_e:%b %Y}"
FORECAST_LABEL = f"{_fs:%b %Y} – {_fe:%b %Y}"
FORECAST_LABEL_LONG = f"{_fs:%B %Y} – {_fe:%B %Y}"


def ramadan_periods(start, end):
    """Ramadan periods overlapping [start, end], clipped to that window."""
    out = []
    for s, e in RAMADAN:
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        if e >= pd.Timestamp(start) and s <= pd.Timestamp(end):
            out.append((max(s, pd.Timestamp(start)), min(e, pd.Timestamp(end)), s))
    return out


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic calendar flags shared by data generation and modelling."""
    df = pd.DataFrame(index=pd.DatetimeIndex(dates, name="date"))
    df["ramadan"] = 0
    for s, e in RAMADAN:
        df.loc[s:e, "ramadan"] = 1
    df["hari_raya"] = df.index.isin(pd.to_datetime(HARI_RAYA)).astype(int)
    df["public_holiday"] = df.index.isin(pd.to_datetime(PUBLIC_HOLIDAYS)).astype(int)
    df.loc[df["hari_raya"] == 1, "public_holiday"] = 0   # Raya modelled separately
    df["year_end_hols"] = ((df.index.month == 12) & (df.index.day >= 15)).astype(int)
    # Payday campaign: "Gaji Deals" run on the 25th-28th of every month
    df["payday_window"] = ((df.index.day >= 25) & (df.index.day <= 28)).astype(int)
    return df


# ----------------------------------------------------------------------------
# Chart style (validated categorical palette, recessive axes)
# ----------------------------------------------------------------------------
COLORS = {
    "actual": "#257de0",     # blue
    "forecast": "#f47230",   # orange
    "alt": "#00b894",        # aqua
    "muted": "#9c9c9c",
    "text": "#191919",
    "text2": "#666666",
    "grid": "#e6e6e6",
}
OUTLET_COLORS = dict(zip(OUTLETS, ["#257de0", "#f47230", "#00b894"]))


# ----------------------------------------------------------------------------
# Font: Times New Roman (Windows/macOS), else metric-identical Liberation Serif
# ----------------------------------------------------------------------------
FONT_CANDIDATES = {
    # style: list of possible file locations, first match wins
    "regular": ["C:/Windows/Fonts/times.ttf",
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/Library/Fonts/Times New Roman.ttf",
                "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"],
    "bold": ["C:/Windows/Fonts/timesbd.ttf",
             "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
             "/Library/Fonts/Times New Roman Bold.ttf",
             "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"],
    "italic": ["C:/Windows/Fonts/timesi.ttf",
               "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
               "/Library/Fonts/Times New Roman Italic.ttf",
               "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf",
               "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"],
    "bolditalic": ["C:/Windows/Fonts/timesbi.ttf",
                   "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf",
                   "/Library/Fonts/Times New Roman Bold Italic.ttf",
                   "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"],
}
_DEJAVU = {"regular": "DejaVuSerif.ttf", "bold": "DejaVuSerif-Bold.ttf",
           "italic": "DejaVuSerif-Italic.ttf", "bolditalic": "DejaVuSerif-BoldItalic.ttf"}


def report_fonts() -> dict:
    """Paths to the four font styles used in the PDF (last resort: DejaVu Serif from matplotlib)."""
    import matplotlib
    out = {}
    for style, paths in FONT_CANDIDATES.items():
        found = next((p for p in paths if Path(p).exists()), None)
        out[style] = found or str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / _DEJAVU[style])
    return out


def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": COLORS["text2"],
        "axes.edgecolor": "#cccccc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": COLORS["text2"],
        "ytick.color": COLORS["text2"],
        "text.color": COLORS["text"],
        "lines.linewidth": 1.5,
        "legend.frameon": False,
    })
