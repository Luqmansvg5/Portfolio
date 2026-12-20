# %% [markdown]
# # Step 1 – Generate a (deliberately messy) synthetic dataset
# KopiKita is a fictional 3-outlet café chain in the Klang Valley.
# We simulate daily revenue driven by trend, weekday, Ramadan, Hari Raya,
# public holidays, payday promotions, rain and temperature, then inject the
# kind of data-quality problems you see in real POS exports.

# %%
import numpy as np
import pandas as pd

import config

rng = np.random.default_rng(config.SEED)
dates = pd.date_range(config.START_DATE, config.END_DATE, freq="D")
cal = config.calendar_features(dates)

# %% Weather (shared across outlets – same metro area)
month = dates.month
# Northeast monsoon: wetter Nov–Jan; drier Jun–Jul
rain_mean = np.array([11, 7, 8, 9, 8, 5, 5, 6, 7, 9, 13, 13])[month - 1]
rain_mm = np.where(rng.random(len(dates)) < 0.55, rng.exponential(rain_mean * 1.6), 0.0)
temp_c = (31.5 + 0.8 * np.sin(2 * np.pi * (dates.dayofyear - 60) / 365.25)
          - 0.06 * rain_mm + rng.normal(0, 0.9, len(dates)))

# %% Demand model (log scale)
t_years = (dates - dates[0]).days / 365.25
dow_effect = np.array([-0.05, -0.07, -0.04, 0.00, 0.06, 0.28, 0.20])[dates.dayofweek]
promo = np.where(cal["payday_window"] == 1,
                 rng.random(len(dates)) < 0.9,          # planned payday deals
                 rng.random(len(dates)) < 0.03).astype(int)  # ad-hoc flash promos

log_driver = (
    0.09 * t_years                                       # ~9% yearly growth
    + dow_effect
    + 0.04 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    - 0.16 * cal["ramadan"].values
    - 0.38 * cal["hari_raya"].values
    + 0.12 * cal["public_holiday"].values
    + 0.08 * cal["year_end_hols"].values
    + 0.20 * promo
    - 0.005 * rain_mm
    + 0.025 * (temp_c - 31.5)
)

outlet_base = {"Shah Alam": 4200, "Petaling Jaya": 4900, "Kuala Lumpur": 5800}
rows = []
for outlet, base in outlet_base.items():
    # AR(1) noise -> realistic day-to-day persistence
    eps = np.zeros(len(dates))
    shocks = rng.normal(0, 0.06, len(dates))
    for i in range(1, len(dates)):
        eps[i] = 0.35 * eps[i - 1] + shocks[i]
    revenue = base * np.exp(log_driver + eps)
    avg_ticket = 13.5 + 0.6 * t_years + rng.normal(0, 0.5, len(dates))
    transactions = np.round(revenue / avg_ticket)
    df = pd.DataFrame({
        "date": dates, "outlet": outlet,
        "revenue_rm": revenue.round(2), "transactions": transactions,
        "promo": promo, "temp_c": temp_c.round(1), "rain_mm": rain_mm.round(1),
    })
    rows.append(df)
raw = pd.concat(rows, ignore_index=True)

# A real closure: KL outlet renovated for one week
reno = (raw["outlet"] == "Kuala Lumpur") & raw["date"].between("2025-06-10", "2025-06-16")
raw.loc[reno, ["revenue_rm", "transactions"]] = 0

# %% Inject data-quality problems
n = len(raw)
raw = raw.astype({"revenue_rm": object, "promo": object, "date": object, "temp_c": float})
raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")

# 1) Mixed date formats (DD/MM/YYYY from a different POS terminal)
idx = rng.choice(n, int(0.15 * n), replace=False)
raw.loc[idx, "date"] = pd.to_datetime(raw.loc[idx, "date"]).dt.strftime("%d/%m/%Y")

# 2) Inconsistent outlet names
variants = {"Shah Alam": ["shah alam", "SHAH ALAM ", "ShahAlam"],
            "Petaling Jaya": ["PJ", "petaling jaya", "Petaling  Jaya"],
            "Kuala Lumpur": ["KL", "kuala lumpur ", "K.Lumpur"]}
idx = rng.choice(n, int(0.10 * n), replace=False)
raw.loc[idx, "outlet"] = [rng.choice(variants[o]) for o in raw.loc[idx, "outlet"]]

# 3) Revenue exported as text with currency symbols
idx = rng.choice(n, int(0.08 * n), replace=False)
raw.loc[idx, "revenue_rm"] = [f"RM {float(v):,.2f}" for v in raw.loc[idx, "revenue_rm"]]

# 4) Missing values
raw.loc[rng.choice(n, int(0.02 * n), replace=False), "revenue_rm"] = np.nan
raw.loc[rng.choice(n, int(0.03 * n), replace=False), "temp_c"] = np.nan
raw.loc[rng.choice(n, int(0.02 * n), replace=False), "rain_mm"] = np.nan

# 5) Data-entry errors: extra zero typed, and negative refunds keyed as sales
num_rev = pd.to_numeric(raw["revenue_rm"], errors="coerce")
good = num_rev.gt(0).to_numpy().nonzero()[0]
idx = rng.choice(good, 12, replace=False)
raw.loc[idx, "revenue_rm"] = (num_rev[idx] * 10).round(2)
idx = rng.choice(good, 6, replace=False)
raw.loc[idx, "revenue_rm"] = (-num_rev[idx]).round(2)

# 6) Some temperatures logged in Fahrenheit
idx = rng.choice(raw["temp_c"].dropna().index, 40, replace=False)
raw.loc[idx, "temp_c"] = (raw.loc[idx, "temp_c"] * 9 / 5 + 32).round(1)

# 7) Promo flag in many encodings
enc = {1: ["Y", "yes", "1", "TRUE"], 0: ["N", "no", "0", "FALSE"]}
raw["promo"] = [rng.choice(enc[int(p)]) for p in raw["promo"]]

# 8) Duplicate rows (double upload) and missing days (failed sync)
dups = raw.sample(int(0.01 * n), random_state=config.SEED)
raw = raw.drop(raw.sample(int(0.005 * n), random_state=7).index)
raw = pd.concat([raw, dups]).sample(frac=1, random_state=1).reset_index(drop=True)

raw.to_csv(config.RAW_FILE, index=False)
print(f"Raw dataset written: {config.RAW_FILE}  ({len(raw):,} rows)")
print(raw.head(10).to_string())
