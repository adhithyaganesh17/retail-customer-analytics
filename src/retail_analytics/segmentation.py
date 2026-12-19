"""RFM metrics, rule-based RFM segments, and K-means validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config


def compute_rfm(sales: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """Recency (days), Frequency (distinct invoices), Monetary (total revenue).

    ``snapshot`` defaults to the day after the last transaction (10 Dec 2011 for
    the UCI file), so a customer who bought on the final day has Recency = 1.
    """
    if snapshot is None:
        snapshot = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    g = sales.groupby("CustomerID")
    rfm = pd.DataFrame({
        "Recency": (snapshot - g["InvoiceDate"].max()).dt.days,
        "Frequency": g["InvoiceNo"].nunique(),
        "Monetary": g["Revenue"].sum(),
        "FirstPurchase": g["InvoiceDate"].min(),
        "LastPurchase": g["InvoiceDate"].max(),
        "Country": g["Country"].agg(lambda s: s.mode().iat[0]),
    })
    rfm["AOV"] = rfm["Monetary"] / rfm["Frequency"]
    rfm["TenureDays"] = (snapshot - rfm["FirstPurchase"]).dt.days
    rfm.attrs["snapshot"] = snapshot
    return rfm


def _quintile(s: pd.Series, ascending: bool) -> pd.Series:
    """1-5 score by quintile; ties broken by rank so bins are always filled."""
    r = s.rank(method="first", ascending=ascending)
    return pd.qcut(r, 5, labels=[1, 2, 3, 4, 5]).astype(int)


def score_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    out = rfm.copy()
    out["R"] = _quintile(out["Recency"], ascending=False)   # recent -> 5
    out["F"] = _quintile(out["Frequency"], ascending=True)
    out["M"] = _quintile(out["Monetary"], ascending=True)
    out["FM"] = ((out["F"] + out["M"]) / 2).round().astype(int)
    out["RFM_Score"] = out["R"].astype(str) + out["F"].astype(str) + out["M"].astype(str)
    out["Segment"] = [assign_segment(r, fm) for r, fm in zip(out["R"], out["FM"])]
    return out


def assign_segment(r: int, fm: int) -> str:
    """Map R score and combined F/M score to six business segments.

    Grid (R rows x FM columns) - every cell maps to exactly one segment:
      R>=4, FM>=4 -> Champions        R>=4, FM<=2 -> Promising (new/recent, low value)
      R>=3, FM>=3 -> Loyal            R==3, FM<=2 -> Need Attention
      R<=2, FM>=3 -> At Risk          R<=2, FM<=2 -> Hibernating
    """
    if r >= 4 and fm >= 4:
        return "Champions"
    if r >= 3 and fm >= 3:
        return "Loyal"
    if r >= 4:
        return "Promising"
    if r == 3:
        return "Need Attention"
    if fm >= 3:
        return "At Risk"
    return "Hibernating"


def segment_summary(scored: pd.DataFrame) -> pd.DataFrame:
    total_rev = scored["Monetary"].sum()
    s = (scored.groupby("Segment")
         .agg(Customers=("Monetary", "size"), Revenue=("Monetary", "sum"),
              AvgCLV_Historical=("Monetary", "mean"), MedianRecency=("Recency", "median"),
              AvgFrequency=("Frequency", "mean"), AvgAOV=("AOV", "mean"))
         .reindex(config.RFM_SEGMENT_ORDER).dropna(how="all"))
    s["CustomerShare"] = s["Customers"] / s["Customers"].sum()
    s["RevenueShare"] = s["Revenue"] / total_rev
    return s


def kmeans_validation(scored: pd.DataFrame, k_range=range(2, 9)) -> dict:
    """Cluster log-transformed, standardised RFM; report elbow + silhouette,
    and agreement between the chosen K-means solution and the rule-based segments."""
    X = np.log1p(scored[["Recency", "Frequency", "Monetary"]].clip(lower=0))
    Xs = StandardScaler().fit_transform(X)
    rows = []
    sample = np.random.RandomState(config.RANDOM_STATE).choice(
        len(Xs), size=min(len(Xs), 3000), replace=False)
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(Xs)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Xs[sample], km.labels_[sample])})
    diag = pd.DataFrame(rows)
    # choose k in the business-usable range 4-6 with the best silhouette
    pick = diag[diag["k"].between(4, 6)].sort_values("silhouette", ascending=False).iloc[0]
    k = int(pick["k"])
    km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(Xs)
    labels = pd.Series(km.labels_, index=scored.index, name="Cluster")
    profile = (scored.assign(Cluster=labels)
               .groupby("Cluster")[["Recency", "Frequency", "Monetary"]].median()
               .assign(Customers=labels.value_counts().sort_index()))
    return {
        "diagnostics": diag,
        "chosen_k": k,
        "labels": labels,
        "cluster_profile": profile,
        "ari_vs_rule_segments": adjusted_rand_score(scored["Segment"], labels),
        "crosstab": pd.crosstab(scored["Segment"], labels),
    }


def revenue_concentration(monetary: pd.Series, top_fracs=(0.01, 0.05, 0.10, 0.20)) -> pd.DataFrame:
    s = monetary.sort_values(ascending=False)
    total = s.sum()
    rows = []
    for f in top_fracs:
        n = max(1, int(round(len(s) * f)))
        rows.append({"TopShareOfCustomers": f, "Customers": n,
                     "Revenue": s.iloc[:n].sum(), "RevenueShare": s.iloc[:n].sum() / total})
    return pd.DataFrame(rows)
