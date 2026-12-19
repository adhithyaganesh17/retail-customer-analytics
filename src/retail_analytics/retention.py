"""Cohort retention analysis and churn prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config


# --------------------------------------------------------------------------- #
# Cohorts
# --------------------------------------------------------------------------- #
def cohort_matrix(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (counts, retention %) with cohorts = month of first purchase and
    columns = months since first purchase (0 = acquisition month)."""
    # The final month (Dec 2011) only covers 1-9 Dec, so it would show artificially
    # low retention; it is excluded from the cohort matrix.
    last = sales["InvoiceMonth"].max()
    d = sales.loc[sales["InvoiceMonth"] < last, ["CustomerID", "InvoiceMonth"]].drop_duplicates()
    d["Cohort"] = d.groupby("CustomerID")["InvoiceMonth"].transform("min")
    d["Period"] = ((d["InvoiceMonth"].dt.year - d["Cohort"].dt.year) * 12
                   + (d["InvoiceMonth"].dt.month - d["Cohort"].dt.month))
    counts = d.pivot_table(index="Cohort", columns="Period", values="CustomerID",
                           aggfunc="nunique")
    retention = counts.div(counts[0], axis=0)
    counts.index = counts.index.strftime("%Y-%m")
    retention.index = retention.index.strftime("%Y-%m")
    return counts, retention


def retention_kpis(sales: pd.DataFrame, counts: pd.DataFrame, retention: pd.DataFrame) -> dict:
    """Headline retention metrics.

    * month1_retention_weighted: share of all customers acquired (excluding the
      final, partial month) who bought again in the following calendar month.
    * repeat_customer_rate: share of customers with >1 invoice.
    * month_over_month: of customers active in month m, % also active in m+1
      (average over complete month pairs; Dec-2011 is partial and excluded).
    """
    full = counts.iloc[:-1]  # last cohort has no observed month 1
    m1 = float(full[1].sum() / full[0].sum()) if 1 in full else np.nan
    inv = sales.groupby("CustomerID")["InvoiceNo"].nunique()
    active = sales.groupby("InvoiceMonth")["CustomerID"].apply(set).sort_index()
    months = list(active.index)[:-1]  # drop partial final month
    mom = [len(active[a] & active[b]) / len(active[a]) for a, b in zip(months[:-1], months[1:])]
    return {
        "month1_retention_weighted": m1,
        "month3_retention_weighted": float(counts.iloc[:-3][3].sum() / counts.iloc[:-3][0].sum()),
        "repeat_customer_rate": float((inv > 1).mean()),
        "avg_month_over_month_retention": float(np.mean(mom)),
        "avg_month_over_month_churn": float(1 - np.mean(mom)),
        "first_cohort_month11_retention": float(retention.iloc[0].get(11, np.nan)),
        "first_cohort_label": retention.index[0],
        "first_cohort_size": int(counts.iloc[0, 0]),
    }


# --------------------------------------------------------------------------- #
# Churn model
# --------------------------------------------------------------------------- #
def churn_dataset(sales: pd.DataFrame, returns: pd.DataFrame,
                  window_days: int = config.CHURN_WINDOW_DAYS) -> pd.DataFrame:
    """Features from data *before* the cutoff; label = no purchase in the final
    ``window_days`` days. Only customers acquired before the cutoff are included,
    so there is no information leakage from the label window."""
    end = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    cutoff = end - pd.Timedelta(days=window_days)
    past = sales[sales["InvoiceDate"] < cutoff]
    fut_buyers = set(sales.loc[sales["InvoiceDate"] >= cutoff, "CustomerID"])
    g = past.groupby("CustomerID")
    inv = past.groupby(["CustomerID", "InvoiceNo"]).agg(
        dt=("InvoiceDate", "min"), rev=("Revenue", "sum")).reset_index()
    inv = inv.sort_values(["CustomerID", "dt"])
    inv["gap"] = inv.groupby("CustomerID")["dt"].diff().dt.days
    ig = inv.groupby("CustomerID")
    recent = past[past["InvoiceDate"] >= cutoff - pd.Timedelta(days=90)]
    past_ret = returns[returns["InvoiceDate"] < cutoff].groupby("CustomerID")["InvoiceNo"].nunique()

    X = pd.DataFrame({
        "recency_days": (cutoff - g["InvoiceDate"].max()).dt.days,
        "frequency": g["InvoiceNo"].nunique(),
        "monetary": g["Revenue"].sum(),
        "tenure_days": (cutoff - g["InvoiceDate"].min()).dt.days,
        "avg_order_value": ig["rev"].mean(),
        "avg_days_between_orders": ig["gap"].mean(),
        "unique_products": g["StockCode"].nunique(),
        "avg_unit_price": g["UnitPrice"].mean(),
        "orders_last_90d": recent.groupby("CustomerID")["InvoiceNo"].nunique(),
        "returns_count": past_ret,
        "is_uk": g["Country"].agg(lambda s: int(s.mode().iat[0] == "United Kingdom")),
    })
    X = X[X["frequency"].notna()]
    X["orders_last_90d"] = X["orders_last_90d"].fillna(0)
    X["returns_count"] = X["returns_count"].reindex(X.index).fillna(0)
    # single-order customers: use tenure as the "gap" so the feature is defined
    X["avg_days_between_orders"] = X["avg_days_between_orders"].fillna(X["tenure_days"])
    X["log_monetary"] = np.log1p(X["monetary"].clip(lower=0))
    X = X.drop(columns="monetary")
    X["churned"] = (~X.index.isin(fut_buyers)).astype(int)
    X.attrs["cutoff"] = cutoff
    return X


def train_churn_models(ds: pd.DataFrame) -> dict:
    y = ds["churned"].values
    X = ds.drop(columns="churned")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=config.RANDOM_STATE)
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Gradient Boosting": GradientBoostingClassifier(random_state=config.RANDOM_STATE),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    results, fitted = [], {}
    for name, mdl in models.items():
        cv_auc = cross_val_score(mdl, Xtr, ytr, cv=cv, scoring="roc_auc")
        mdl.fit(Xtr, ytr)
        proba = mdl.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results.append({
            "model": name, "cv_auc_mean": cv_auc.mean(), "cv_auc_std": cv_auc.std(),
            "test_auc": roc_auc_score(yte, proba), "test_accuracy": accuracy_score(yte, pred),
            "test_precision": precision_score(yte, pred), "test_recall": recall_score(yte, pred),
            "test_f1": f1_score(yte, pred),
        })
        fitted[name] = mdl
    res = pd.DataFrame(results).set_index("model")
    best = res["cv_auc_mean"].idxmax()  # select on CV, not on the test set
    pi = permutation_importance(fitted[best], Xte, yte, scoring="roc_auc", n_repeats=10,
                                random_state=config.RANDOM_STATE)
    imp = (pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                         "std": pi.importances_std})
           .sort_values("importance", ascending=False).reset_index(drop=True))
    lr = fitted["Logistic Regression"]
    coefs = pd.Series(lr[-1].coef_[0], index=X.columns).sort_values()
    return {"metrics": res, "best_model": best, "importance": imp, "lr_coefficients": coefs,
            "baseline_churn_rate": float(y.mean()), "n_customers": int(len(y)),
            "n_test": int(len(yte)), "models": fitted, "X_columns": list(X.columns)}
