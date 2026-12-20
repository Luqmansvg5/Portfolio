# %% [markdown]
# # Step 4 – Statistical modelling & forecasting
# Four models are compared on a 90-day hold-out (back-test):
# 1. Seasonal naive         – repeat the last observed week (baseline to beat)
# 2. Holt-Winters           – exponential smoothing, damped trend + weekly season
# 3. OLS regression         – log(revenue) on trend, weekday, seasonality, events, weather
# 4. Regression + AR errors – same drivers, plus AR(p) errors for day-to-day persistence
# The chosen model is refit on all data. Forecast uncertainty is estimated by
# Monte Carlo simulation: 2,000 futures, each with resampled weather and
# simulated AR noise -> daily and monthly 95% prediction intervals.

# %%
import json
import warnings

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config

warnings.filterwarnings("ignore")
config.set_style()
C = config.COLORS
rm_k = mtick.FuncFormatter(lambda x, _: f"RM {x/1000:,.0f}k")

chain = pd.read_csv(config.CHAIN_FILE, parse_dates=["date"], index_col="date").asfreq("D")
y = np.log(chain["revenue_rm"])
T0 = chain.index[0]

# Weather climatology (monthly means) – used for any day where weather is "unknown"
clim = chain.groupby(chain.index.month)[["temp_c", "rain_mm"]].mean()


# %% Feature engineering
def make_features(idx: pd.DatetimeIndex, observed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Design matrix. If `observed` is None, promo = planned payday deals and
    weather = monthly climatology (i.e. what we would know in advance)."""
    cal = config.calendar_features(idx)
    X = pd.DataFrame(index=idx)
    X["trend_years"] = (idx - T0).days / 365.25
    for d, name in zip(range(1, 7), ["tue", "wed", "thu", "fri", "sat", "sun"]):
        X[name] = (idx.dayofweek == d).astype(int)
    doy = idx.dayofyear
    for k in (1, 2):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    if observed is not None:
        X["promo"] = observed["promo"].values
        X["rain_mm"] = observed["rain_mm"].values
        X["temp_c"] = observed["temp_c"].values
    else:
        X["promo"] = cal["payday_window"].values
        X["rain_mm"] = clim.loc[idx.month, "rain_mm"].values
        X["temp_c"] = clim.loc[idx.month, "temp_c"].values
    X["temp_c"] = X["temp_c"] - 31.5            # centre so intercept is meaningful
    for col in ["public_holiday", "hari_raya", "ramadan", "year_end_hols"]:
        X[col] = cal[col].values
    return X.astype(float)


X_all = make_features(chain.index, chain)
train_idx = chain.index[:-config.HOLDOUT_DAYS]
test_idx = chain.index[-config.HOLDOUT_DAYS:]
y_tr, y_te = y.loc[train_idx], chain.loc[test_idx, "revenue_rm"]
X_tr = X_all.loc[train_idx]
X_te_ahead = make_features(test_idx)          # honest: planned promos + climatology


def metrics(actual, pred):
    err = actual - pred
    return {"MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE_pct": float(np.mean(np.abs(err / actual)) * 100),
            "total_error_pct": float((pred.sum() / actual.sum() - 1) * 100)}


preds, results = {}, {}

# %% Model 1 – Seasonal naive
last_week = np.exp(y_tr.iloc[-7:]).values
preds["Seasonal naive"] = pd.Series(np.resize(last_week, len(test_idx)), index=test_idx)

# %% Model 2 – Holt-Winters (log scale)
hw = ExponentialSmoothing(y_tr, trend="add", damped_trend=True, seasonal="add",
                          seasonal_periods=7).fit(optimized=True)
s2 = np.var(hw.resid)
preds["Holt-Winters"] = np.exp(hw.forecast(len(test_idx)) + s2 / 2)

# %% Model 3 – OLS multiple regression
ols = sm.OLS(y_tr, sm.add_constant(X_tr)).fit()
ols_fc = ols.get_prediction(sm.add_constant(X_te_ahead, has_constant="add")).summary_frame(alpha=0.05)
preds["OLS regression"] = pd.Series(np.exp(ols_fc["mean"] + ols.scale / 2).values, index=test_idx)

# %% Model 4 – Regression with AR(p) errors (p chosen by BIC, which favours simpler models)
# Many regressors make the likelihood hard to optimise, so we warm-start the
# optimiser from the OLS solution (a standard, robust trick).
ARX = "Regression + AR errors"


def fit_arx(y_, X_, p):
    Xc = sm.add_constant(X_, has_constant="add")
    base = sm.OLS(y_, Xc).fit()
    start = np.r_[base.params.values, [0.3] + [0.0] * (p - 1), base.scale]
    return SARIMAX(y_, exog=Xc, order=(p, 0, 0), trend="n").fit(
        start_params=start, disp=False, method="lbfgs", maxiter=500)


def mc_paths(res, y_hist, X_hist, X_future, weather_hist, n_sims=2000, seed=config.SEED):
    """Monte Carlo futures: log(rev) = X*beta + u,  u_t = sum(phi_j u_{t-j}) + e_t.
    Weather for each future day is resampled from historical days in the same month."""
    rng = np.random.default_rng(seed)
    cols = ["const"] + list(X_future.columns)
    beta = res.params[cols].values
    phi = res.params.filter(like="ar.L").values
    sigma = np.sqrt(res.params["sigma2"])
    H, months = len(X_future), X_future.index.month
    Xs = np.repeat(sm.add_constant(X_future, has_constant="add")[cols].values[None], n_sims, 0)
    r_i, t_i = cols.index("rain_mm"), cols.index("temp_c")
    for m in np.unique(months):
        pool = weather_hist.loc[weather_hist.index.month == m, ["rain_mm", "temp_c"]].values
        pos = np.where(months == m)[0]
        draw = pool[rng.integers(0, len(pool), (n_sims, len(pos)))]
        Xs[:, pos, r_i], Xs[:, pos, t_i] = draw[..., 0], draw[..., 1] - 31.5
    mean_log = Xs @ beta
    u_hist = (y_hist - sm.add_constant(X_hist, has_constant="add")[cols].values @ beta).values
    u = np.zeros((n_sims, H + len(phi)))
    u[:, :len(phi)] = u_hist[-len(phi):]          # last p residuals, oldest first
    for h in range(H):
        k = h + len(phi)
        u[:, k] = u[:, k - len(phi):k][:, ::-1] @ phi + rng.normal(0, sigma, n_sims)
    return pd.DataFrame(np.exp(mean_log + u[:, len(phi):]).T, index=X_future.index)


order_bic = {f"AR({p})": fit_arx(y_tr, X_tr, p).bic for p in (1, 2, 3)}
best_p = int(min(order_bic, key=order_bic.get)[3])
arx = fit_arx(y_tr, X_tr, best_p)
bt_paths = mc_paths(arx, y_tr, X_tr, X_te_ahead, chain.loc[train_idx])
preds[ARX] = bt_paths.mean(axis=1)
arx_lo, arx_hi = bt_paths.quantile(0.025, axis=1), bt_paths.quantile(0.975, axis=1)
print("BIC by error order:", {k: round(v, 1) for k, v in order_bic.items()}, "-> AR", best_p)

# %% Back-test scoreboard
board = pd.DataFrame({name: metrics(y_te, p) for name, p in preds.items()}).T
board = board.sort_values("MAPE_pct")
board.to_csv(config.TAB_DIR / "backtest_metrics.csv")
print("\nBack-test (last 90 days):\n", board.round(2))
coverage = float(((y_te >= arx_lo) & (y_te <= arx_hi)).mean() * 100)
print(f"95% interval coverage in back-test: {coverage:.1f}%")

# Residual diagnostics: OLS errors are autocorrelated, AR errors fix that
lb_ols = acorr_ljungbox(ols.resid, lags=[14])["lb_pvalue"].iloc[0]
lb_arx = acorr_ljungbox(arx.resid, lags=[14])["lb_pvalue"].iloc[0]

# %% Figure 5 – back-test chart
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.fill_between(test_idx, arx_lo, arx_hi, color=C["forecast"], alpha=0.15,
                lw=0, label="95% prediction interval")
ax.plot(test_idx, y_te, color=C["actual"], lw=1.6, label="Actual")
ax.plot(test_idx, preds[ARX], color=C["forecast"], lw=1.6, label=ARX)
ax.plot(test_idx, preds["Seasonal naive"], color=C["muted"], lw=1.2, ls="--",
        label="Seasonal naive (baseline)")
ax.yaxis.set_major_formatter(rm_k)
ax.set_title(f"Back-test: last {config.HOLDOUT_DAYS} days held out")
ax.legend(loc="upper left", ncols=4, fontsize=8)
ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
fig.savefig(config.FIG_DIR / "fig5_backtest.png")
plt.close(fig)

# %% Figure 7 – residual autocorrelation, OLS vs AR errors
fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
for ax, res, title, col in [(axes[0], ols.resid, "OLS residuals", C["muted"]),
                            (axes[1], arx.resid, "Regression + AR-error residuals", C["forecast"])]:
    r = acf(res, nlags=21)[1:]
    ax.bar(range(1, 22), r, color=col, width=0.6)
    band = 1.96 / np.sqrt(len(res))
    ax.axhspan(-band, band, color=C["actual"], alpha=0.10, lw=0)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Lag (days)")
axes[0].set_ylabel("Autocorrelation")
fig.savefig(config.FIG_DIR / "fig7_residual_acf.png")
plt.close(fig)

# %% Refit chosen model on ALL data and forecast the future
final = fit_arx(y, X_all, best_p)
fut_idx = pd.date_range(chain.index[-1] + pd.Timedelta(days=1), periods=config.FORECAST_DAYS)
X_fut = make_features(fut_idx)
sims = mc_paths(final, y, X_all, X_fut, chain)
fc_df = pd.DataFrame({"forecast_rm": sims.mean(axis=1),
                      "lower95_rm": sims.quantile(0.025, axis=1),
                      "upper95_rm": sims.quantile(0.975, axis=1)}, index=fut_idx)
fc_df.index.name = "date"
fc_df.round(2).to_csv(config.TAB_DIR / "forecast_90d.csv")

# Monthly totals: sum each simulated path, then take quantiles
monthly_paths = sims.groupby(sims.index.to_period("M")).sum()
monthly = pd.DataFrame({
    "forecast_rm": fc_df["forecast_rm"].groupby(fc_df.index.to_period("M")).sum(),
    "lower95_rm": monthly_paths.quantile(0.025, axis=1),
    "upper95_rm": monthly_paths.quantile(0.975, axis=1),
})
ly = chain["revenue_rm"].groupby(chain.index.to_period("M")).sum()
monthly["same_month_last_year_rm"] = [ly.get(p - 12, np.nan) for p in monthly.index]
monthly["yoy_pct"] = (monthly["forecast_rm"] / monthly["same_month_last_year_rm"] - 1) * 100
monthly.index = monthly.index.strftime("%b %Y")
monthly.round(0).to_csv(config.TAB_DIR / "forecast_monthly.csv")
print("\nMonthly forecast:\n", monthly.round(0))

# %% Figure 6 – forecast chart
hist = chain["revenue_rm"].iloc[-150:]
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(hist.index, hist, color=C["actual"], lw=1.2, label="Actual")
ax.fill_between(fut_idx, fc_df["lower95_rm"], fc_df["upper95_rm"], color=C["forecast"],
                alpha=0.15, lw=0, label="95% prediction interval")
ax.plot(fut_idx, fc_df["forecast_rm"], color=C["forecast"], lw=1.6, label="Forecast")
ax.axvline(chain.index[-1], color="#999999", lw=0.8, ls=":")
for s_, e_, _ in config.ramadan_periods(fut_idx[0], fut_idx[-1]):
    ax.axvspan(s_, e_, color=C["muted"], alpha=0.12, lw=0)
    ax.text(s_ + pd.Timedelta(days=1), ax.get_ylim()[0] * 1.02, " Ramadan", fontsize=8,
            color=C["text2"], va="bottom")
ax.yaxis.set_major_formatter(rm_k)
ax.set_title(f"90-day revenue forecast, {config.FORECAST_LABEL}")
ax.legend(loc="upper left", ncols=3, fontsize=8)
ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
fig.savefig(config.FIG_DIR / "fig6_forecast.png")
plt.close(fig)

# %% Figure 4 – driver effects from the final model (with true values for validation)
drivers = [  # (column, label, scale, true effect used to generate the data)
    ("promo", "Promotion day", 1, 0.20),
    ("sat", "Saturday (vs Monday)", 1, 0.33),
    ("sun", "Sunday (vs Monday)", 1, 0.25),
    ("public_holiday", "Public holiday", 1, 0.12),
    ("fri", "Friday (vs Monday)", 1, 0.11),
    ("trend_years", "Underlying growth (per year)", 1, 0.09),
    ("year_end_hols", "Year-end school holidays", 1, 0.08),
    ("temp_c", "Temperature +1°C", 1, 0.025),
    ("rain_mm", "Rain +10 mm", 10, -0.05),
    ("ramadan", "Ramadan", 1, -0.16),
    ("hari_raya", "Hari Raya (first 3 days)", 1, -0.38),
]
ci = final.conf_int()
eff = pd.DataFrame([{
    "driver": lab,
    "effect_pct": (np.exp(final.params[c] * k) - 1) * 100,
    "low_pct": (np.exp(ci.loc[c, 0] * k) - 1) * 100,
    "high_pct": (np.exp(ci.loc[c, 1] * k) - 1) * 100,
    "p_value": final.pvalues[c],
    "true_pct": (np.exp(true) - 1) * 100,
} for c, lab, k, true in drivers]).sort_values("effect_pct")
eff.to_csv(config.TAB_DIR / "driver_effects.csv", index=False)

fig, ax = plt.subplots(figsize=(7.2, 3.9))
cols = [C["actual"] if v >= 0 else C["forecast"] for v in eff["effect_pct"]]
ax.barh(eff["driver"], eff["effect_pct"], color=cols, height=0.6)
ax.errorbar(eff["effect_pct"], eff["driver"],
            xerr=[eff["effect_pct"] - eff["low_pct"], eff["high_pct"] - eff["effect_pct"]],
            fmt="none", ecolor=C["text"], elinewidth=1, capsize=2.5)
ax.scatter(eff["true_pct"], eff["driver"], marker="D", s=22, color=C["text"], zorder=5,
           label="True value used to simulate the data")
ax.legend(loc="lower right", fontsize=8)
for i, v in enumerate(eff["effect_pct"]):
    ax.text(v + (2.5 if v >= 0 else -2.5), i, f"{v:+.1f}%", va="center",
            ha="left" if v >= 0 else "right", fontsize=8, color=C["text2"])
ax.axvline(0, color="#999999", lw=0.8)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.set_xlim(eff["low_pct"].min() - 12, eff["high_pct"].max() + 12)
ax.set_title("What drives daily revenue? (effect on revenue, 95% CI)")
fig.savefig(config.FIG_DIR / "fig4_drivers.png")
plt.close(fig)

# %% Plain-language notes about the forecast period (used in the report text)
peak = fc_df["forecast_rm"].idxmax()
pf = X_fut.loc[peak]
peak_reasons = [f"a {peak:%A}"]
if pf["promo"]: peak_reasons.append("in the payday promotion window")
if pf["year_end_hols"]: peak_reasons.append("during year-end school holidays")
if pf["public_holiday"]: peak_reasons.append(f"a public holiday ({config.HOLIDAY_NAMES[str(peak.date())]})")

month_notes = {}
for per, days in fc_df.groupby(fc_df.index.to_period("M")).groups.items():
    d = pd.DatetimeIndex(days)
    hols = sorted({config.HOLIDAY_NAMES[str(x.date())] for x in d if str(x.date()) in config.HOLIDAY_NAMES},
                  key=lambda h: min(x for x in d if config.HOLIDAY_NAMES.get(str(x.date())) == h))
    month_notes[per.strftime("%b %Y")] = {
        "holidays": hols,
        "ramadan_days": int(X_fut.loc[d, "ramadan"].sum()),
        "weekend_days": int((d.dayofweek >= 5).sum()),
        "year_end_days": int(X_fut.loc[d, "year_end_hols"].sum()),
    }

ram_fc = None
for s_, e_, true_start in config.ramadan_periods(fut_idx[0], fut_idx[-1]):
    prev = [pd.Timestamp(a) for a, _ in config.RAMADAN if pd.Timestamp(a).year == true_start.year - 1]
    ram_fc = {"start": f"{true_start:%-d %b %Y}",
              "days_earlier_than_last_year": int((prev[0].replace(year=true_start.year) - true_start).days)
              if prev else None}

cal_te = config.calendar_features(test_idx)
bt_events = [n for n, c in [("Ramadan", "ramadan"), ("Hari Raya", "hari_raya"),
                            ("year-end holidays", "year_end_hols")] if cal_te[c].sum() > 0]

# %% Save results for the report
out = {
    "chosen_model": ARX,
    "lowest_mape_model": board.index[0],
    "ar_order": best_p,
    "ar_phi": final.params.filter(like="ar.L").round(3).tolist(),
    "order_bic": order_bic,
    "backtest": board.round(4).to_dict(orient="index"),
    "interval_coverage_pct": coverage,
    "ljungbox_p_ols": float(lb_ols),
    "ljungbox_p_ar": float(lb_arx),
    "ols_r2": float(ols.rsquared),
    "ols_adj_r2": float(ols.rsquared_adj),
    "forecast_total_rm": float(fc_df["forecast_rm"].sum()),
    "forecast_total_lower_rm": float(sims.sum().quantile(0.025)),
    "forecast_total_upper_rm": float(sims.sum().quantile(0.975)),
    "forecast_avg_daily_rm": float(fc_df["forecast_rm"].mean()),
    "monthly": monthly.round(2).to_dict(orient="index"),
    "peak_day": str(fc_df["forecast_rm"].idxmax().date()),
    "peak_day_rm": float(fc_df["forecast_rm"].max()),
    "peak_day_reasons": peak_reasons,
    "month_notes": month_notes,
    "ramadan_in_forecast": ram_fc,
    "backtest_window": f"{test_idx[0]:%b}–{test_idx[-1]:%b %Y}",
    "backtest_events": bt_events,
}
with open(config.RESULTS_FILE, "w") as f:
    json.dump(out, f, indent=2, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("monthly", "backtest")}, indent=2))
print(eff.round(2).to_string(index=False))
