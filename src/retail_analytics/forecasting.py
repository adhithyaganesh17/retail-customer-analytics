"""Weekly revenue forecasting with a time-ordered hold-out."""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def weekly_revenue(sales: pd.DataFrame) -> pd.Series:
    """Weekly (Mon-Sun) revenue; partial first and last weeks are dropped."""
    s = sales.set_index("InvoiceDate")["Revenue"].resample("W-SUN").sum()
    first, last = sales["InvoiceDate"].min(), sales["InvoiceDate"].max()
    if first.weekday() != 0:
        s = s.iloc[1:]
    if last.weekday() != 6:
        s = s.iloc[:-1]
    s.index.freq = "W-SUN"
    return s


def _metrics(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return {"RMSE": float(np.sqrt(np.mean((y - yhat) ** 2))),
            "MAE": float(np.mean(np.abs(y - yhat))),
            "MAPE": float(np.mean(np.abs((y - yhat) / y)))}


def _best_arima(train):
    best = None
    for p, d, q in itertools.product(range(3), range(2), range(3)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = ARIMA(train, order=(p, d, q), trend="n" if d else "c").fit()
            if best is None or m.aic < best[1].aic:
                best = ((p, d, q), m)
        except Exception:  # noqa: BLE001 - some orders fail to converge
            continue
    return best


def backtest(weekly: pd.Series, test_weeks: int = 12) -> dict:
    train, test = weekly.iloc[:-test_weeks], weekly.iloc[-test_weeks:]
    h = len(test)
    preds = {
        "Naive (last week)": np.repeat(train.iloc[-1], h),
        "Moving average (4 wk)": np.repeat(train.iloc[-4:].mean(), h),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hw = ExponentialSmoothing(train, trend="add", damped_trend=True).fit()
    preds["Holt (damped trend)"] = hw.forecast(h).values
    order, ar = _best_arima(train)
    preds[f"ARIMA{order}"] = ar.forecast(h).values
    table = pd.DataFrame({k: _metrics(test, v) for k, v in preds.items()}).T.sort_values("RMSE")
    fc = pd.DataFrame(preds, index=test.index)
    fc.insert(0, "Actual", test.values)
    return {"train": train, "test": test, "forecasts": fc, "metrics": table,
            "arima_order": order, "best_model": table.index[0]}


def forward_forecast(weekly: pd.Series, horizon: int = 8) -> pd.DataFrame:
    """Refit Holt damped-trend on all complete weeks; simple residual-based 80% band."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(weekly, trend="add", damped_trend=True).fit()
    f = m.forecast(horizon)
    sd = np.std(m.resid, ddof=1)
    z = 1.2816
    steps = np.arange(1, horizon + 1)
    return pd.DataFrame({"Forecast": f.values,
                         "Lower80": np.maximum(f.values - z * sd * np.sqrt(steps), 0),
                         "Upper80": f.values + z * sd * np.sqrt(steps)}, index=f.index)
