"""Customer Lifetime Value.

* Historical CLV  = total revenue per customer in the observation window.
* Predictive CLV  = BG/NBD (purchase count & P(alive)) x Gamma-Gamma (spend per
  purchase), discounted monthly over ``config.CLV_HORIZON_MONTHS``.

Both models are implemented directly with scipy (Fader, Hardie & Lee 2005;
Fader & Hardie 2013) to avoid the unmaintained ``lifetimes`` dependency. Time
unit is weeks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1

from . import config


# --------------------------------------------------------------------------- #
# Summary table (frequency / recency / T / monetary) - "lifetimes" convention
# --------------------------------------------------------------------------- #
def rfm_summary(sales: pd.DataFrame, end: pd.Timestamp, start: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per customer, purchases aggregated to calendar days.

    frequency = number of *repeat* purchase days; recency = weeks between first and
    last purchase; T = weeks between first purchase and ``end``; monetary = mean
    revenue per repeat purchase day (0 if no repeats).
    """
    d = sales[(sales["InvoiceDate"] < end)]
    if start is not None:
        d = d[d["InvoiceDate"] >= start]
    daily = (d.assign(Day=d["InvoiceDate"].dt.normalize())
             .groupby(["CustomerID", "Day"])["Revenue"].sum().reset_index())
    first = daily.groupby("CustomerID")["Day"].transform("min")
    daily["is_repeat"] = daily["Day"] > first
    g = daily.groupby("CustomerID")
    out = pd.DataFrame({
        "frequency": g["is_repeat"].sum().astype(int),
        "recency": (g["Day"].max() - g["Day"].min()).dt.days / 7.0,
        "T": (end.normalize() - g["Day"].min()).dt.days / 7.0,
    })
    rep = daily[daily["is_repeat"]].groupby("CustomerID")["Revenue"].mean()
    out["monetary"] = rep.reindex(out.index).fillna(0.0)
    return out


# --------------------------------------------------------------------------- #
# BG/NBD
# --------------------------------------------------------------------------- #
@dataclass
class BGNBD:
    r: float = np.nan
    alpha: float = np.nan
    a: float = np.nan
    b: float = np.nan

    @staticmethod
    def _negll(logp, x, tx, T):
        r, alpha, a, b = np.exp(logp)
        A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
        A2 = betaln(a, b + x) - betaln(a, b)
        A3 = -(r + x) * np.log(alpha + T)
        with np.errstate(divide="ignore", invalid="ignore"):
            A4 = np.where(x > 0,
                          np.log(a) - np.log(np.maximum(b + x - 1, 1e-12))
                          - (r + x) * np.log(alpha + tx), -np.inf)
        ll = A1 + A2 + np.logaddexp(A3, A4)
        return -ll.sum()

    def fit(self, x, tx, T):
        x, tx, T = map(np.asarray, (x, tx, T))
        res = minimize(self._negll, x0=np.log([1.0, 10.0, 1.0, 1.0]), args=(x, tx, T),
                       method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-8})
        self.r, self.alpha, self.a, self.b = np.exp(res.x)
        self.converged_ = bool(res.success)
        self.loglik_ = -res.fun
        return self

    def p_alive(self, x, tx, T):
        x, tx, T = map(np.asarray, (x, tx, T))
        r, al, a, b = self.r, self.alpha, self.a, self.b
        term = np.where(x > 0, (a / (b + x - 1)) * ((al + T) / (al + tx)) ** (r + x), 0.0)
        return 1.0 / (1.0 + term)

    def expected_purchases(self, t, x, tx, T):
        """E[# purchases in (T, T+t] | x, tx, T]."""
        x, tx, T = map(np.asarray, (x, tx, T))
        r, al, a, b = self.r, self.alpha, self.a, self.b
        z = t / (al + T + t)
        hyp = hyp2f1(r + x, b + x, a + b + x - 1, z)
        num = (a + b + x - 1) / (a - 1) * (1 - ((al + T) / (al + T + t)) ** (r + x) * hyp)
        den = 1 + np.where(x > 0, (a / (b + x - 1)) * ((al + T) / (al + tx)) ** (r + x), 0.0)
        return num / den

    def params(self):
        return {"r": self.r, "alpha": self.alpha, "a": self.a, "b": self.b}


# --------------------------------------------------------------------------- #
# Gamma-Gamma (spend per transaction)
# --------------------------------------------------------------------------- #
@dataclass
class GammaGamma:
    p: float = np.nan
    q: float = np.nan
    v: float = np.nan

    @staticmethod
    def _negll(logp, x, m):
        p, q, v = np.exp(logp)
        ll = (gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(v)
              + (p * x - 1) * np.log(m) + p * x * np.log(x) - (p * x + q) * np.log(x * m + v))
        return -ll.sum()

    def fit(self, x, m):
        x, m = np.asarray(x, float), np.asarray(m, float)
        res = minimize(self._negll, x0=np.log([1.0, 2.0, 100.0]), args=(x, m),
                       method="Nelder-Mead", options={"maxiter": 20000})
        self.p, self.q, self.v = np.exp(res.x)
        self.converged_ = bool(res.success)
        return self

    def expected_spend(self, x, m):
        x, m = np.asarray(x, float), np.asarray(m, float)
        p, q, v = self.p, self.q, self.v
        pop_mean = p * v / (q - 1)
        w = p * x / (p * x + q - 1)
        return np.where(x > 0, (1 - w) * pop_mean + w * m, pop_mean)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def holdout_validation(sales: pd.DataFrame, holdout_days: int = 90) -> dict:
    """Fit BG/NBD on the calibration period, compare predicted vs actual repeat
    purchase days in the hold-out window (customer-level and in aggregate)."""
    end = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    cal_end = end - pd.Timedelta(days=holdout_days)
    cal = rfm_summary(sales, cal_end)
    m = BGNBD().fit(cal["frequency"], cal["recency"], cal["T"])
    pred = m.expected_purchases(holdout_days / 7.0, cal["frequency"], cal["recency"], cal["T"])
    hold = sales[(sales["InvoiceDate"] >= cal_end) & (sales["InvoiceDate"] < end)]
    actual = (hold.assign(Day=hold["InvoiceDate"].dt.normalize())
              .groupby("CustomerID")["Day"].nunique()
              .reindex(cal.index).fillna(0))
    comp = pd.DataFrame({"predicted": pred, "actual": actual.values}, index=cal.index)
    err = comp["predicted"] - comp["actual"]
    by_freq = (comp.assign(freq_bucket=cal["frequency"].clip(upper=7))
               .groupby("freq_bucket")[["predicted", "actual"]].mean())
    gap = pd.cut(cal["T"] - cal["recency"], [-1, 4, 8, 13, 20, 30, 60],
                 labels=["0-4", "4-8", "8-13", "13-20", "20-30", "30+"])
    by_gap = (comp.assign(weeks_since_last=gap).groupby("weeks_since_last", observed=True)
              .agg(customers=("actual", "size"), predicted=("predicted", "mean"),
                   actual=("actual", "mean")))
    return {
        "calibration_end": cal_end, "holdout_days": holdout_days,
        "customers": int(len(comp)),
        "pred_total": float(comp["predicted"].sum()), "actual_total": float(comp["actual"].sum()),
        "mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean())),
        "corr": float(comp.corr().iloc[0, 1]),
        "by_frequency": by_freq, "by_gap": by_gap,
        "params": m.params(),
    }


def predictive_clv(sales: pd.DataFrame, horizon_months: int = config.CLV_HORIZON_MONTHS,
                   annual_discount: float = config.ANNUAL_DISCOUNT_RATE) -> tuple[pd.DataFrame, dict]:
    """Fit on the full window; return per-customer predicted CLV table + params."""
    end = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    s = rfm_summary(sales, end)
    bg = BGNBD().fit(s["frequency"], s["recency"], s["T"])
    rep = s[s["frequency"] > 0]
    gg = GammaGamma().fit(rep["frequency"], rep["monetary"])

    monthly_d = (1 + annual_discount) ** (1 / 12) - 1
    weeks_per_month = 52.0 / 12
    spend = gg.expected_spend(s["frequency"], s["monetary"])
    clv = np.zeros(len(s))
    prev = np.zeros(len(s))
    for mth in range(1, horizon_months + 1):
        cum = bg.expected_purchases(mth * weeks_per_month, s["frequency"], s["recency"], s["T"])
        clv += (cum - prev) * spend / (1 + monthly_d) ** mth
        prev = cum
    s["exp_purchases_horizon"] = prev
    s["p_alive"] = bg.p_alive(s["frequency"], s["recency"], s["T"])
    s["exp_spend_per_purchase"] = spend
    s["CLV_pred"] = clv
    info = {"bgnbd": bg.params(), "gamma_gamma": {"p": gg.p, "q": gg.q, "v": gg.v},
            "horizon_months": horizon_months, "annual_discount_rate": annual_discount,
            "bgnbd_converged": bg.converged_, "gg_converged": gg.converged_,
            "mean_dropout_prob_per_purchase": bg.a / (bg.a + bg.b),
            "freq_monetary_corr": float(rep[["frequency", "monetary"]].corr().iloc[0, 1])}
    return s, info
