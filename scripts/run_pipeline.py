"""End-to-end pipeline: raw data -> cleaned tables -> analysis -> figures & metrics.

Usage (from the repo root):
    python scripts/run_pipeline.py                # uses data/raw/Online Retail.xlsx or downloads
    python scripts/run_pipeline.py --raw path.xlsx

Outputs:
    data/processed/*.parquet   cleaned fact/dimension tables + customer table
    outputs/tables/*.csv       every table quoted in the report
    outputs/figures/*.png      every figure in the report
    outputs/metrics.json       every headline number quoted in the report
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_analytics import (clv, config, data, forecasting, products,  # noqa: E402
                              retention, segmentation, viz)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pipeline")
F, T = config.FIGURES, config.TABLES


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp, pd.Period)):
        return str(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def main(raw_path: str | None = None) -> dict:
    t0 = time.time()
    M: dict = {}

    # ------------------------------------------------------------------ 1. data
    cache = config.DATA_PROCESSED / "raw.parquet"
    if raw_path is None and cache.exists():
        raw = pd.read_parquet(cache)
    else:
        raw = data.load_raw(raw_path)
        raw.to_parquet(cache, index=False)
    M["raw_profile"] = data.profile_raw(raw)
    sales, returns, rep = data.clean(raw)
    rep.to_frame().to_csv(T / "cleaning_log.csv", index=False)
    M["cleaning"] = rep.steps
    M["clean"] = {
        "rows": len(sales), "rows_pct_of_raw": len(sales) / len(raw),
        "invoices": sales["InvoiceNo"].nunique(), "customers": sales["CustomerID"].nunique(),
        "products": sales["StockCode"].nunique(), "countries": sales["Country"].nunique(),
        "date_min": sales["InvoiceDate"].min(), "date_max": sales["InvoiceDate"].max(),
    }
    sales.to_parquet(config.DATA_PROCESSED / "sales_clean.parquet", index=False)
    returns.to_parquet(config.DATA_PROCESSED / "returns.parquet", index=False)
    star = data.build_star_schema(sales)
    with sqlite3.connect(config.DATA_PROCESSED / "retail.db") as con:
        for name, tbl in star.items():
            tbl.to_sql(name, con, if_exists="replace", index=False)

    # ------------------------------------------------------------------ 2. EDA
    total_rev = sales["Revenue"].sum()
    orders = sales.groupby("InvoiceNo").agg(rev=("Revenue", "sum"), cust=("CustomerID", "first"))
    per_cust = sales.groupby("CustomerID").agg(spend=("Revenue", "sum"), orders=("InvoiceNo", "nunique"))
    monthly = sales.groupby("InvoiceMonth")["Revenue"].sum()
    monthly.to_csv(T / "monthly_revenue.csv")
    country = (sales.groupby("Country").agg(Revenue=("Revenue", "sum"), Customers=("CustomerID", "nunique"))
               .sort_values("Revenue", ascending=False))
    country["RevenueShare"] = country["Revenue"] / total_rev
    country.to_csv(T / "revenue_by_country.csv")
    M["eda"] = {
        "total_revenue": total_rev, "units_sold": int(sales["Quantity"].sum()),
        "orders": len(orders), "aov_mean": orders["rev"].mean(), "aov_median": orders["rev"].median(),
        "spend_per_customer_mean": per_cust["spend"].mean(),
        "spend_per_customer_median": per_cust["spend"].median(),
        "orders_per_customer_mean": per_cust["orders"].mean(),
        "orders_per_customer_median": per_cust["orders"].median(),
        "single_order_customers_share": (per_cust["orders"] == 1).mean(),
        "purchase_frequency": len(orders) / len(per_cust),
        "uk_revenue_share": country.loc["United Kingdom", "RevenueShare"],
        "uk_customer_share": country.loc["United Kingdom", "Customers"] / len(per_cust),
        "top_countries_ex_uk": country.drop("United Kingdom").head(5)["Revenue"].to_dict(),
        "peak_month": monthly.idxmax(), "peak_month_revenue": monthly.max(),
        "monthly_revenue": {k.strftime("%Y-%m"): v for k, v in monthly.items()},
        "orders_per_customer_dist": per_cust["orders"].clip(upper=10).value_counts().sort_index().to_dict(),
    }
    viz.monthly_revenue(monthly, F / "01_monthly_revenue.png")
    viz.hbar(country.drop("United Kingdom").head(10)["Revenue"],
             "Top 10 countries outside the UK by revenue", F / "02_top_countries_ex_uk.png")

    # ------------------------------------------------------------------ 3. RFM
    rfm = segmentation.compute_rfm(sales)
    scored = segmentation.score_rfm(rfm)
    seg = segmentation.segment_summary(scored)
    km = segmentation.kmeans_validation(scored)
    conc = segmentation.revenue_concentration(scored["Monetary"])
    conc.to_csv(T / "revenue_concentration.csv", index=False)
    km["diagnostics"].to_csv(T / "kmeans_diagnostics.csv", index=False)
    km["cluster_profile"].to_csv(T / "kmeans_cluster_profile.csv")
    km["crosstab"].to_csv(T / "kmeans_vs_rfm_segments.csv")
    M["rfm"] = {
        "snapshot_date": rfm.attrs["snapshot"],
        "kmeans_chosen_k": km["chosen_k"],
        "kmeans_silhouette": float(km["diagnostics"].set_index("k").loc[km["chosen_k"], "silhouette"]),
        "kmeans_ari_vs_rules": km["ari_vs_rule_segments"],
        "concentration": conc.to_dict(orient="records"),
    }
    viz.rfm_scatter(scored, F / "03_rfm_scatter.png")
    viz.concentration_curve(scored["Monetary"], F / "05_revenue_concentration.png")

    # ------------------------------------------------------------------ 4. CLV
    val = clv.holdout_validation(sales, holdout_days=90)
    val["by_frequency"].to_csv(T / "clv_holdout_by_frequency.csv")
    val["by_gap"].to_csv(T / "clv_holdout_by_weeks_since_last.csv")
    pclv, clv_info = clv.predictive_clv(sales)
    cust = scored.join(pclv[["frequency", "recency", "T", "exp_purchases_horizon",
                             "exp_spend_per_purchase", "CLV_pred"]])
    top_pred = cust["CLV_pred"].sort_values(ascending=False)
    n10 = int(round(len(top_pred) * 0.10))
    M["clv"] = {
        "historical_mean": cust["Monetary"].mean(), "historical_median": cust["Monetary"].median(),
        "pred_12m_total": cust["CLV_pred"].sum(), "pred_12m_mean": cust["CLV_pred"].mean(),
        "pred_12m_median": cust["CLV_pred"].median(),
        "top10pct_pred_clv_share": top_pred.iloc[:n10].sum() / top_pred.sum(),
        "model": clv_info,
        "holdout": {k: v for k, v in val.items() if k not in ("by_frequency", "by_gap")},
        "holdout_by_gap": val["by_gap"].reset_index().astype({"weeks_since_last": str}).to_dict(orient="records"),
    }

    # ------------------------------------------------------------------ 5. cohorts & churn
    counts, ret = retention.cohort_matrix(sales)
    counts.to_csv(T / "cohort_counts.csv")
    ret.to_csv(T / "cohort_retention.csv")
    M["retention"] = retention.retention_kpis(sales, counts, ret)
    viz.cohort_heatmap(ret, F / "07_cohort_retention.png")

    ds = retention.churn_dataset(sales, returns)
    ch = retention.train_churn_models(ds)
    ch["metrics"].to_csv(T / "churn_model_metrics.csv")
    ch["importance"].to_csv(T / "churn_feature_importance.csv", index=False)
    ch["lr_coefficients"].to_csv(T / "churn_lr_coefficients.csv")
    M["churn"] = {
        "definition": f"no purchase in final {config.CHURN_WINDOW_DAYS} days",
        "cutoff": ds.attrs["cutoff"], "customers": ch["n_customers"], "test_customers": ch["n_test"],
        "churn_rate": ch["baseline_churn_rate"], "best_model": ch["best_model"],
        "metrics": ch["metrics"].to_dict(orient="index"),
        "top_features": ch["importance"].head(5).to_dict(orient="records"),
    }
    viz.churn_importance(ch["importance"], F / "08_churn_importance.png")

    # score current customers (features as of the snapshot) with the best model
    best = ch["models"][ch["best_model"]]
    now_feat = _features_as_of_end(sales, returns, ch["X_columns"])
    cust["churn_risk"] = pd.Series(best.predict_proba(now_feat)[:, 1], index=now_feat.index)

    seg = seg.join(cust.groupby("Segment").agg(AvgCLV_Pred=("CLV_pred", "mean"),
                                               TotalCLV_Pred=("CLV_pred", "sum"),
                                               AvgChurnRisk=("churn_risk", "mean")))
    seg["PredCLVShare"] = seg["TotalCLV_Pred"] / seg["TotalCLV_Pred"].sum()
    seg.to_csv(T / "segment_summary.csv")
    M["segments"] = seg.reset_index().to_dict(orient="records")
    viz.segment_share(seg, F / "04_segment_share.png")
    viz.clv_by_segment(seg, F / "06_clv_by_segment.png")

    # ------------------------------------------------------------------ 6. products
    prod = products.product_table(sales)
    prod.to_csv(T / "products.csv")
    cats = products.category_summary(sales)
    cats.to_csv(T / "category_summary.csv")
    pdm = products.price_demand(sales, prod)
    pdm["bands"].to_csv(T / "price_bands.csv")
    anom = products.pricing_anomalies(sales, prod)
    anom.to_csv(T / "pricing_anomalies.csv")
    vv = products.volume_vs_value(prod)
    vv.to_csv(T / "volume_vs_value.csv")
    M["products"] = {
        "top5_revenue": prod.head(5)[["Description", "Revenue", "Units"]].reset_index().to_dict(orient="records"),
        "top5_units": prod.nlargest(5, "Units")[["Description", "Units", "Revenue"]].reset_index().to_dict(orient="records"),
        "pareto": products.pareto(prod),
        "spearman_price_units": pdm["spearman_rho"], "spearman_p": pdm["spearman_p"],
        "loglog_slope": pdm["loglog_slope"],
        "price_bands": pdm["bands"].reset_index().astype({"PriceBand": str}).to_dict(orient="records"),
        "categories": cats.head(8)[["Revenue", "RevenueShare"]].to_dict(orient="index"),
        "other_category_share": float(cats.loc["Other", "RevenueShare"]) if "Other" in cats.index else 0.0,
        "pricing_anomalies_count": len(anom),
        "pricing_anomalies_top": anom.head(5)[["Description", "MinPrice", "MaxPrice", "MedianPrice", "Revenue"]]
        .reset_index().to_dict(orient="records"),
        "volume_not_value": vv.head(5)[["Description", "Units", "Revenue", "MedianPrice"]].reset_index().to_dict(orient="records"),
        "returns": products.returns_summary(returns, sales),
    }
    viz.hbar(prod.head(10).set_index("Description")["Revenue"], "Top 10 products by revenue",
             F / "09_top_products_revenue.png")
    viz.hbar(cats["Revenue"], "Revenue by inferred product category (keyword rules)",
             F / "10_category_revenue.png", color=viz.SERIES[2])
    viz.price_bands(pdm["bands"], F / "11_price_vs_demand.png")

    # ------------------------------------------------------------------ 7. forecast
    wk = forecasting.weekly_revenue(sales)
    wk.to_csv(T / "weekly_revenue.csv")
    bt = forecasting.backtest(wk, test_weeks=12)
    bt["metrics"].to_csv(T / "forecast_backtest_metrics.csv")
    bt["forecasts"].to_csv(T / "forecast_backtest.csv")
    fwd = forecasting.forward_forecast(wk, horizon=8)
    fwd.to_csv(T / "forecast_forward.csv")
    M["forecast"] = {
        "weeks": len(wk), "test_weeks": 12, "test_start": bt["test"].index[0],
        "best_model": bt["best_model"], "metrics": bt["metrics"].to_dict(orient="index"),
        "arima_order": bt["arima_order"], "forward": fwd.reset_index()
        .rename(columns={"index": "week"}).to_dict(orient="records"),
    }
    viz.forecast_plot(wk, bt, None, F / "12_forecast.png")

    # ------------------------------------------------------------------ 8. impact scenarios
    M["scenarios"] = _scenarios(cust, seg, total_rev)

    # ------------------------------------------------------------------ save
    cust.to_parquet(config.DATA_PROCESSED / "customers.parquet")
    cust.reset_index().to_csv(T / "customers.csv", index=False)
    M["runtime_seconds"] = round(time.time() - t0, 1)
    (config.OUTPUTS / "metrics.json").write_text(json.dumps(M, indent=2, default=_json_default))
    log.info("Pipeline finished in %.1fs", M["runtime_seconds"])
    return M


def _features_as_of_end(sales, returns, cols):
    """Re-use churn_dataset's feature logic with the cutoff moved to the end of data."""
    shifted = sales.copy()
    extra = shifted.iloc[[-1]].copy()
    # add a dummy future row so that cutoff = real end; it is dropped from features
    extra["InvoiceDate"] = shifted["InvoiceDate"].max() + pd.Timedelta(days=config.CHURN_WINDOW_DAYS)
    extra["CustomerID"] = -1
    ds = retention.churn_dataset(pd.concat([shifted, extra], ignore_index=True), returns)
    ds = ds.drop(index=-1, errors="ignore")
    return ds[cols]


def _scenarios(cust: pd.DataFrame, seg: pd.DataFrame, total_rev: float) -> dict:
    """Conservative, formula-driven impact scenarios. Every input is computed
    from the data; the uplift percentages are explicit levers, not predictions."""
    out = {}
    # A. Win back a share of At-Risk customers at their own historical yearly spend
    ar = cust[cust["Segment"] == "At Risk"]
    ar_annual = (ar["Monetary"] / np.maximum(ar["TenureDays"], 365) * 365)
    out["at_risk_winback"] = {
        "customers": len(ar), "historical_revenue": ar["Monetary"].sum(),
        "median_annualised_spend": ar_annual.median(),
        "formula": "customers x reactivation_rate x median annualised spend",
        "by_rate": {f"{r:.0%}": len(ar) * r * ar_annual.median() for r in (0.05, 0.10, 0.15)},
    }
    # B. Reduce churn in the mid-tier (Loyal + Need Attention).
    #    Expected revenue at risk = sum(churn_risk_i x annualised historical spend_i);
    #    a relative churn reduction of u saves u x that amount.
    mid = cust[cust["Segment"].isin(["Loyal", "Need Attention"])]
    mid_annual = mid["Monetary"] / np.maximum(mid["TenureDays"], 365) * 365
    at_risk_value = float((mid["churn_risk"] * mid_annual).sum())
    out["mid_tier_churn_reduction"] = {
        "customers": len(mid), "annualised_revenue": float(mid_annual.sum()),
        "mean_churn_risk": float(mid["churn_risk"].mean()),
        "expected_revenue_at_risk": at_risk_value,
        "formula": "relative churn reduction x sum(churn_risk x annualised spend)",
        "by_reduction": {f"{u:.0%}": {"revenue": u * at_risk_value,
                                      "pct_of_annual_revenue": u * at_risk_value / total_rev}
                         for u in (0.10, 0.20, 0.30)},
    }
    # C. Protect Champions: revenue at stake among high-risk Champions
    champ = cust[cust["Segment"] == "Champions"]
    hr = champ[champ["churn_risk"] >= 0.5]
    out["champions_at_risk"] = {
        "champions": len(champ), "high_risk_champions": len(hr),
        "their_historical_revenue": hr["Monetary"].sum(),
        "their_pred_12m_clv": hr["CLV_pred"].sum(),
    }
    # D. Value at stake from all customers the model flags (risk >= 0.5) with above-median CLV
    flag = cust[(cust["churn_risk"] >= 0.5) & (cust["CLV_pred"] >= cust["CLV_pred"].median())]
    out["flagged_valuable"] = {"customers": len(flag), "pred_12m_clv": flag["CLV_pred"].sum(),
                               "historical_revenue": flag["Monetary"].sum()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="path to Online Retail.xlsx/.csv")
    main(ap.parse_args().raw)
