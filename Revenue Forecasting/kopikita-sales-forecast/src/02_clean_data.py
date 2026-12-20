# %% [markdown]
# # Step 2 – Clean the raw POS export
# Every fix is counted in a cleaning log, which goes into the PDF report.

# %%
import re

import numpy as np
import pandas as pd

import config

raw = pd.read_csv(config.RAW_FILE, dtype=str)
df = raw.copy()
log = []                       # (step, rows affected)


def record(step, n):
    log.append({"step": step, "rows_affected": int(n)})
    print(f"{step:<55} {int(n):>6,}")


record("Raw rows loaded", len(df))

# %% 1. Standardise outlet names
def norm_outlet(s: str) -> str:
    key = re.sub(r"[^a-z]", "", str(s).lower())
    mapping = {"shahalam": "Shah Alam", "pj": "Petaling Jaya", "petalingjaya": "Petaling Jaya",
               "kl": "Kuala Lumpur", "kualalumpur": "Kuala Lumpur", "klumpur": "Kuala Lumpur"}
    return mapping.get(key, np.nan)

before = df["outlet"].copy()
df["outlet"] = df["outlet"].map(norm_outlet)
record("Outlet names standardised", (before != df["outlet"]).sum())
assert df["outlet"].notna().all(), "Unknown outlet label found"

# %% 2. Parse mixed date formats (ISO and DD/MM/YYYY)
iso = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
dmy = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
record("Dates converted from DD/MM/YYYY", (iso.isna() & dmy.notna()).sum())
df["date"] = iso.fillna(dmy)
assert df["date"].notna().all()

# %% 3. Revenue text -> number
txt = df["revenue_rm"].str.contains("RM", na=False)
df["revenue_rm"] = pd.to_numeric(df["revenue_rm"].str.replace(r"[RM,\s]", "", regex=True),
                                 errors="coerce")
df["transactions"] = pd.to_numeric(df["transactions"], errors="coerce")
record("Revenue strings like 'RM 1,234.50' converted", txt.sum())

# %% 4. Promo flag -> 0/1
promo_map = {"y": 1, "yes": 1, "1": 1, "true": 1, "n": 0, "no": 0, "0": 0, "false": 0}
df["promo"] = df["promo"].str.strip().str.lower().map(promo_map)
record("Promo flags harmonised to 0/1", len(df))

# %% 5. Temperature: Fahrenheit -> Celsius
df["temp_c"] = pd.to_numeric(df["temp_c"], errors="coerce")
df["rain_mm"] = pd.to_numeric(df["rain_mm"], errors="coerce")
f_mask = df["temp_c"] > 50
df.loc[f_mask, "temp_c"] = ((df.loc[f_mask, "temp_c"] - 32) * 5 / 9).round(1)
record("Temperatures converted from Fahrenheit", f_mask.sum())

# %% 6. Duplicates
n0 = len(df)
df = df.drop_duplicates()
record("Exact duplicate rows removed", n0 - len(df))
n0 = len(df)
df = df.sort_values("date").drop_duplicates(["date", "outlet"], keep="first")
record("Duplicate date x outlet keys removed", n0 - len(df))

# %% 7. Fill calendar gaps (days missing from the export)
full_idx = pd.MultiIndex.from_product(
    [pd.date_range(config.START_DATE, config.END_DATE), config.OUTLETS], names=["date", "outlet"])
n0 = len(df)
df = df.set_index(["date", "outlet"]).reindex(full_idx).reset_index()
record("Missing outlet-days re-inserted (to be imputed)", len(df) - n0)

# %% 8. Invalid values -> NaN
neg = df["revenue_rm"] < 0
df.loc[neg, "revenue_rm"] = np.nan
record("Negative revenue (refund keyed as sale) set to missing", neg.sum())

# Closures: runs of zero revenue are genuine (renovation) – flag, don't treat as demand
df["closed"] = (df["revenue_rm"] == 0).astype(int)
record("Closure days flagged (revenue = 0)", df["closed"].sum())
df.loc[df["closed"] == 1, ["revenue_rm", "transactions"]] = np.nan

# Outliers: compare with same-outlet, same-weekday rolling median (robust baseline)
df = df.sort_values(["outlet", "date"])
df["dow"] = df["date"].dt.dayofweek
baseline = (df.groupby(["outlet", "dow"])["revenue_rm"]
              .transform(lambda s: s.rolling(9, center=True, min_periods=3).median()))
ratio = df["revenue_rm"] / baseline
out = (ratio > 3) | (ratio < 0.25)
df.loc[out, "revenue_rm"] = np.nan
record("Outliers (>3x or <0.25x weekday median) set to missing", out.sum())

# %% 9. Impute revenue & transactions (same-weekday rolling median)
for col in ["revenue_rm", "transactions"]:
    miss = df[col].isna()
    fill = (df.groupby(["outlet", "dow"])[col]
              .transform(lambda s: s.rolling(7, center=True, min_periods=2).median()))
    df[col] = df[col].fillna(fill)
    if col == "revenue_rm":
        record("Revenue values imputed (incl. closure days)", miss.sum())
df["revenue_imputed"] = 0
df.loc[df["closed"] == 1, "revenue_imputed"] = 1

# %% 10. Weather & promo: one value per date (chain-wide), interpolate gaps
for col in ["temp_c", "rain_mm"]:
    miss = df[col].isna().sum()
    daily = df.groupby("date")[col].mean().interpolate(limit_direction="both")
    df[col] = df["date"].map(daily).round(1)
    record(f"{col} gaps filled (date mean / interpolation)", miss)
promo_daily = df.groupby("date")["promo"].max().fillna(0)
df["promo"] = df["date"].map(promo_daily).astype(int)

assert df[["revenue_rm", "transactions", "temp_c", "rain_mm"]].notna().all().all()
df = df.drop(columns="dow").sort_values(["date", "outlet"])
df.to_csv(config.CLEAN_OUTLET_FILE, index=False)
record("Clean outlet-day rows written", len(df))

# %% 11. Build chain-level, model-ready table
chain = (df.groupby("date")
           .agg(revenue_rm=("revenue_rm", "sum"), transactions=("transactions", "sum"),
                promo=("promo", "max"), temp_c=("temp_c", "mean"), rain_mm=("rain_mm", "mean"))
           .join(config.calendar_features(pd.date_range(config.START_DATE, config.END_DATE))))
chain["avg_ticket_rm"] = chain["revenue_rm"] / chain["transactions"]
chain = chain.round({"revenue_rm": 2, "temp_c": 1, "rain_mm": 1, "avg_ticket_rm": 2})
chain.to_csv(config.CHAIN_FILE)
pd.DataFrame(log).to_csv(config.TAB_DIR / "cleaning_log.csv", index=False)
print(f"\nChain-level table: {len(chain):,} days -> {config.CHAIN_FILE}")
