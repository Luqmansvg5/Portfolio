# %% [markdown]
# # Step 3 – Exploratory data analysis
# Trend, weekly pattern, outlet mix, event effects and a stationarity test.

# %%
import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

import config

config.set_style()
C = config.COLORS
chain = pd.read_csv(config.CHAIN_FILE, parse_dates=["date"], index_col="date")
outlet = pd.read_csv(config.CLEAN_OUTLET_FILE, parse_dates=["date"])
rm_k = mtick.FuncFormatter(lambda x, _: f"RM {x/1000:,.0f}k")

# %% Summary statistics
summary = chain[["revenue_rm", "transactions", "avg_ticket_rm", "temp_c", "rain_mm"]].describe().T
summary.to_csv(config.TAB_DIR / "summary_stats.csv")
print(summary.round(2))

yearly = chain["revenue_rm"].resample("YE").sum()
days_per_year = chain["revenue_rm"].resample("YE").size()
full_years = [str(k.year) for k, n in days_per_year.items() if n >= 365]
last_year = str(chain.index[-1].year)
print(f"\nAnnual revenue ({last_year} is partial if not in full years {full_years}):\n",
      (yearly / 1e6).round(2))

# %% Figure 1 – daily revenue with 28-day rolling mean
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(chain.index, chain["revenue_rm"], color=C["actual"], alpha=0.25, lw=0.7, label="Daily")
ax.plot(chain.index, chain["revenue_rm"].rolling(28, center=True).mean(),
        color=C["actual"], lw=2, label="28-day average")
ram_hist = config.ramadan_periods(chain.index[0], chain.index[-1])
for s, e, _ in ram_hist:
    ax.axvspan(s, e, color=C["muted"], alpha=0.15, lw=0)
ax.text(ram_hist[0][1] + pd.Timedelta(days=4), ax.get_ylim()[0], " Ramadan (shaded)", fontsize=8,
        color=C["text2"], va="bottom")
ax.yaxis.set_major_formatter(rm_k)
ax.set_title(f"Chain daily revenue, {config.DATA_LABEL}")
ax.legend(loc="upper left", ncols=2)
fig.savefig(config.FIG_DIR / "fig1_daily_revenue.png")
plt.close(fig)

# %% Figure 2 – average revenue by weekday
dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dow = chain.groupby(chain.index.dayofweek)["revenue_rm"].mean()
fig, ax = plt.subplots(figsize=(4.4, 3.2))
bars = ax.bar(dow_names, dow.values, color=C["actual"], width=0.62)
for b, v in zip(bars, dow.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v/1000:.1f}k", ha="center", va="bottom",
            fontsize=8, color=C["text2"])
ax.yaxis.set_major_formatter(rm_k)
ax.set_title("Average revenue by weekday")
fig.savefig(config.FIG_DIR / "fig2_weekday.png")
plt.close(fig)

# %% Figure 3 – monthly revenue by outlet
monthly = (outlet.set_index("date").groupby("outlet")["revenue_rm"].resample("ME").sum()
                 .unstack(0)[config.OUTLETS])
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for o in config.OUTLETS:
    ax.plot(monthly.index, monthly[o], color=config.OUTLET_COLORS[o], lw=1.8)
    ax.text(monthly.index[-1] + pd.Timedelta(days=20), monthly[o].iloc[-1], o, fontsize=8,
            color=C["text"], va="center")
ax.yaxis.set_major_formatter(rm_k)
ax.set_xlim(right=monthly.index[-1] + pd.Timedelta(days=330))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_title("Monthly revenue by outlet")
fig.savefig(config.FIG_DIR / "fig3_outlets.png")
plt.close(fig)

# %% Event effects – simple comparisons with Welch t-tests (raw, before controlling for others)
detr = np.log(chain["revenue_rm"]) - np.log(chain["revenue_rm"]).rolling(56, center=True,
                                                                          min_periods=20).median()
tests = []
for col, label in [("promo", "Promo day"), ("public_holiday", "Public holiday"),
                   ("ramadan", "Ramadan"), ("hari_raya", "Hari Raya")]:
    a, b = detr[chain[col] == 1].dropna(), detr[chain[col] == 0].dropna()
    t, p = stats.ttest_ind(a, b, equal_var=False)
    tests.append({"event": label, "days": int(len(a)),
                  "uplift_pct": (np.exp(a.mean() - b.mean()) - 1) * 100, "p_value": p})
for t_ in tests:
    t_["compared_with"] = "Days without the event"
# Rain: Malaysian Meteorological Department daily bands, each compared with dry days
dry = chain["rain_mm"] < 0.5
bands = [("Light rain (0.5–10 mm)", 0.5, 10.5), ("Moderate rain (11–30 mm)", 10.5, 30.5),
         ("Heavy rain (31 mm and above)", 30.5, np.inf)]
for label, lo, hi in bands:
    band = (chain["rain_mm"] >= lo) & (chain["rain_mm"] < hi)
    a, b = detr[band].dropna(), detr[dry].dropna()
    t, p = stats.ttest_ind(a, b, equal_var=False)
    tests.append({"event": label, "days": int(len(a)), "compared_with": "Dry days",
                  "uplift_pct": (np.exp(a.mean() - b.mean()) - 1) * 100, "p_value": p})
tests = pd.DataFrame(tests)
tests.to_csv(config.TAB_DIR / "event_tests.csv", index=False)
print("\n", tests.round(4))

# %% Stationarity check (Augmented Dickey-Fuller)
adf_level = adfuller(np.log(chain["revenue_rm"]), regression="c", autolag="AIC", result_object=False)
adf_trend = adfuller(np.log(chain["revenue_rm"]), regression="ct", autolag="AIC", result_object=False)
eda = {
    "n_days": int(len(chain)),
    "total_revenue_rm": float(chain["revenue_rm"].sum()),
    "annual_revenue_rm": {str(k.year): float(v) for k, v in yearly.items()},
    "full_years": full_years,
    "last_year": last_year,
    "last_year_months": f"Jan–{chain.index[-1]:%b} {last_year}",
    "avg_daily_last_year_rm": float(chain.loc[last_year, "revenue_rm"].mean()),
    "dry_days": int(dry.sum()),
    "weekday_mean_rm": dict(zip(dow_names, map(float, dow.values))),
    "sat_vs_tue_pct": float((dow.iloc[5] / dow.iloc[1] - 1) * 100),
    "outlet_share_pct": {o: float(v) for o, v in
                         (outlet.groupby("outlet")["revenue_rm"].sum() /
                          outlet["revenue_rm"].sum() * 100).items()},
    "adf_level_p": float(adf_level[1]),
    "adf_trend_p": float(adf_trend[1]),
}
with open(config.TAB_DIR / "eda_results.json", "w") as f:
    json.dump(eda, f, indent=2)
print(json.dumps(eda, indent=2))
