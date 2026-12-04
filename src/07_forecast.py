"""B. Time-series forecast of Ulaanbaatar's mid-year population: 5-year holdout, naive/drift/MA baselines vs Holt & ARIMA."""
import itertools
import json
import warnings

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from config import RAW, TAB
from style import AQUA, BLUE, GRAY, INK2, ORANGE, plt, save

warnings.filterwarnings("ignore")
H = 5

raw = pd.read_csv(RAW / "population_DT_NSO_0300_002V1.csv", encoding="utf-8-sig", dtype=str)
row = raw[raw["Бүс"].str.strip() == "Улаанбаатар"].iloc[0]
s = pd.Series({int(k): float(v) for k, v in row.items() if k.isdigit()}).sort_index() / 1000
actual_2025 = s.get(2025)
s = s.loc[1990:2024]
s.index = pd.PeriodIndex(s.index, freq="Y")
train, test = s.iloc[:-H], s.iloc[-H:]


def best_arima(y):
    best = None
    for p, d, q in itertools.product(range(3), [1, 2], range(3)):
        try:
            m = ARIMA(y, order=(p, d, q), trend="t" if d == 1 else "n").fit()
            if best is None or m.aic < best[1].aic:
                best = ((p, d, q), m)
        except Exception:
            pass
    return best


def forecasts(y, h):
    idx = pd.period_range(y.index[-1] + 1, periods=h, freq="Y")
    drift = (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
    order, ar = best_arima(y)
    return {
        "Naive": pd.Series(y.iloc[-1], idx),
        "Drift (naive + чиг)": pd.Series(y.iloc[-1] + drift * np.arange(1, h + 1), idx),
        "Moving Average (3)": pd.Series(y.iloc[-3:].mean(), idx),
        "Holt (damped)": ExponentialSmoothing(y, trend="add", damped_trend=True).fit().forecast(h),
        f"ARIMA{order}": ar.get_forecast(h).predicted_mean,
    }, ar


fc, ar_train = forecasts(train, H)
rows = []
for name, f in fc.items():
    e = test.values - f.values
    rows.append({"model": name, "RMSE": np.sqrt((e ** 2).mean()), "MAE": np.abs(e).mean(),
                 "MAPE_%": np.abs(e / test.values).mean() * 100})
metrics = pd.DataFrame(rows).round(3)
metrics.to_csv(TAB / "t9_forecast_metrics.csv", index=False, encoding="utf-8-sig")
print(metrics.to_string())

fut, ar_full = forecasts(s, H)
best = metrics.sort_values("RMSE").iloc[0]["model"]
best_key = [k for k in fut if k.split("(")[0] == best.split("(")[0]][0]
ci = ar_full.get_forecast(H).conf_int()
out = pd.DataFrame({k: v.values for k, v in fut.items()}, index=fut[best_key].index.year)
out["ARIMA_lo95"], out["ARIMA_hi95"] = ci.iloc[:, 0].values, ci.iloc[:, 1].values
out.round(1).to_csv(TAB / "t10_forecast_2025_2029.csv", encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
ax = axes[0]
ax.plot(s.index.year[-20:], s.values[-20:], color="#0b0b0b", marker="o", ms=3, label="Бодит")
styles = {"Naive": (GRAY, "--"), "Drift": (ORANGE, "--"), "Moving": (GRAY, ":"), "Holt": (AQUA, "-"), "ARIMA": (BLUE, "-")}
for k, f in fc.items():
    c, ls = next(v for kk, v in styles.items() if k.startswith(kk))
    ax.plot(f.index.year, f.values, color=c, ls=ls, lw=1.8, label=k)
ax.axvspan(test.index.year[0] - .5, test.index.year[-1] + .5, color="#f1f0ec", zorder=0)
ax.text(test.index.year[0] - .3, s.values[-20], "holdout", color=INK2, fontsize=8)
ax.set_title("а. Holdout шалгалт (2020–2024)"); ax.set_xlabel("Он"); ax.set_ylabel("Мянган хүн")
ax.legend(fontsize=7.5, loc="upper left")
ax = axes[1]
ax.plot(s.index.year[-15:], s.values[-15:], color="#0b0b0b", marker="o", ms=3, label="Бодит 2010–2024")
ax.plot(out.index, out[best_key], color=BLUE, marker="o", ms=3, label=f"Таамаг: {best_key}")
ax.plot(out.index, out["Naive"], color=GRAY, ls="--", label="Naive")
arima_key = [k for k in fut if k.startswith("ARIMA")][0]
ax.fill_between(out.index, out["ARIMA_lo95"], out["ARIMA_hi95"], color=BLUE, alpha=.12, label="ARIMA 95% интервал")
if actual_2025:
    ax.scatter([2025], [actual_2025], color=ORANGE, zorder=5, s=40, label="2025 урьдчилсан бодит")
ax.set_title("б. Улаанбаатарын хүн ам, 2025–2029 таамаг"); ax.set_xlabel("Он"); ax.set_ylabel("Мянган хүн")
ax.legend(fontsize=7.5, loc="upper left")
for ax in axes:
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
fig.tight_layout()
save(fig, "fig12_forecast_ub_population.png")

summary = {"series": "Улаанбаатарын жилийн дундаж хүн ам (мянган хүн), 1990–2024",
           "holdout": "2020–2024", "metrics": metrics.to_dict("records"), "best": best,
           "arima_order_train": str(ar_train.model.order), "arima_order_full": str(ar_full.model.order),
           "forecast": out.round(1).reset_index().rename(columns={"index": "year"}).to_dict("records"),
           "actual_2025_preliminary": actual_2025}
(TAB / "forecast_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
print(json.dumps({k: summary[k] for k in ["best", "arima_order_train", "arima_order_full", "actual_2025_preliminary"]}, ensure_ascii=False))
print(out.round(1).to_string())
