"""Executive dashboard - Retail Customer Value & Retention.

Run from the repo root after the pipeline:
    streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT, TBL = ROOT / "outputs", ROOT / "outputs" / "tables"

SEG_COLORS = {"Champions": "#257de0", "Loyal": "#00b894", "Promising": "#008a17",
              "Need Attention": "#f2a600", "At Risk": "#f47230", "Hibernating": "#9c9c9c"}
SEG_ORDER = list(SEG_COLORS)
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

st.set_page_config(page_title="Customer Value & Retention", layout="wide")


@st.cache_data
def load():
    M = json.loads((OUT / "metrics.json").read_text())
    cust = pd.read_csv(TBL / "customers.csv", parse_dates=["FirstPurchase", "LastPurchase"])
    seg = pd.read_csv(TBL / "segment_summary.csv", index_col=0)
    t = {n: pd.read_csv(TBL / f"{n}.csv") for n in
         ["monthly_revenue", "cohort_retention", "products", "category_summary", "price_bands",
          "churn_model_metrics", "churn_feature_importance", "forecast_backtest",
          "weekly_revenue", "revenue_by_country", "forecast_backtest_metrics",
          "pricing_anomalies"]}
    return M, cust, seg, t


if not (OUT / "metrics.json").exists():
    st.error("No outputs found. Run `python scripts/run_pipeline.py` first.")
    st.stop()

M, cust, seg, t = load()
gbp = lambda v: f"£{v/1e6:.2f}M" if v >= 1e6 else f"£{v:,.0f}"  # noqa: E731

st.title("Customer Value & Retention Analytics")
st.caption(f"UCI Online Retail (CC BY 4.0) · UK online gift retailer · "
           f"{M['clean']['date_min'][:10]} to {M['clean']['date_max'][:10]} · "
           f"{M['clean']['customers']:,} customers after cleaning")

# ---- filters -----------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    segs = st.multiselect("Segments", SEG_ORDER, default=SEG_ORDER)
    countries = ["All"] + cust["Country"].value_counts().index.tolist()
    country = st.selectbox("Country", countries)
view = cust[cust["Segment"].isin(segs)]
if country != "All":
    view = view[view["Country"] == country]

k = st.columns(6)
k[0].metric("Revenue", gbp(view["Monetary"].sum()))
k[1].metric("Customers", f"{len(view):,}")
k[2].metric("Avg order value", f"£{view['Monetary'].sum() / max(view['Frequency'].sum(), 1):,.0f}")
k[3].metric("Orders / customer", f"{view['Frequency'].mean():.1f}")
k[4].metric("Pred. 12-m CLV", gbp(view["CLV_pred"].sum()))
k[5].metric("Avg churn risk", f"{view['churn_risk'].mean():.0%}")

tabs = st.tabs(["Segments", "Retention & churn", "Products & pricing", "Sales trend", "Target lists"])

# ---- segments ----------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    s = (view.groupby("Segment").agg(Customers=("Monetary", "size"), Revenue=("Monetary", "sum"),
                                     AvgCLV=("CLV_pred", "mean")).reindex(SEG_ORDER).dropna())
    s["Revenue share"] = s["Revenue"] / s["Revenue"].sum()
    s["Customer share"] = s["Customers"] / s["Customers"].sum()
    fig = go.Figure()
    fig.add_bar(y=s.index, x=s["Customer share"], name="Share of customers", orientation="h",
                marker_color="#b3b3b3", hovertemplate="%{y}: %{x:.1%} of customers<extra></extra>")
    fig.add_bar(y=s.index, x=s["Revenue share"], name="Share of revenue", orientation="h",
                marker_color=[SEG_COLORS[i] for i in s.index],
                hovertemplate="%{y}: %{x:.1%} of revenue<extra></extra>")
    fig.update_layout(title="Share of customers vs share of revenue", barmode="group",
                      xaxis_tickformat=".0%", yaxis_autorange="reversed", height=380,
                      legend_orientation="h", margin=dict(t=50, b=10))
    c1.plotly_chart(fig, width="stretch")
    fig = px.bar(s.reset_index(), x="Segment", y="AvgCLV", color="Segment",
                 color_discrete_map=SEG_COLORS, title="Predicted 12-month CLV per customer")
    fig.update_layout(showlegend=False, height=380, yaxis_tickprefix="£", margin=dict(t=50, b=10))
    c2.plotly_chart(fig, width="stretch")
    fig = px.scatter(view, x="Recency", y="Monetary", color="Segment", log_y=True,
                     color_discrete_map=SEG_COLORS, category_orders={"Segment": SEG_ORDER},
                     hover_data={"CustomerID": True, "Frequency": True, "CLV_pred": ":.0f"},
                     opacity=0.6, title="Customers by recency and spend")
    fig.update_traces(marker_size=6)
    fig.update_layout(height=430, yaxis_tickprefix="£", xaxis_title="Days since last purchase")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(seg.style.format({c: "{:.1%}" for c in seg.columns if "Share" in c or "Risk" in c}
                                  | {c: "£{:,.0f}" for c in ["Revenue", "AvgCLV_Historical", "AvgAOV",
                                                             "AvgCLV_Pred", "TotalCLV_Pred"]}),
                 width="stretch")

# ---- retention ---------------------------------------------------------------
with tabs[1]:
    r = t["cohort_retention"].set_index("Cohort").drop(columns="0")
    fig = px.imshow(r, text_auto=".0%", color_continuous_scale=SEQ, aspect="auto",
                    labels=dict(x="Months since first purchase", y="Cohort", color="Retention"),
                    title="Cohort retention (Dec 2011 excluded: partial month)")
    fig.update_layout(height=520, coloraxis_colorbar_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    R = M["retention"]
    c = st.columns(4)
    c[0].metric("Month-1 retention", f"{R['month1_retention_weighted']:.1%}")
    c[1].metric("Repeat-customer rate", f"{R['repeat_customer_rate']:.1%}")
    c[2].metric("Month-over-month retention", f"{R['avg_month_over_month_retention']:.1%}")
    c[3].metric("90-day churn (model target)", f"{M['churn']['churn_rate']:.1%}")
    c1, c2 = st.columns(2)
    c1.subheader("Churn model performance")
    c1.dataframe(t["churn_model_metrics"].set_index("model").style.format("{:.3f}"),
                 width="stretch")
    imp = t["churn_feature_importance"].head(10)
    fig = px.bar(imp[::-1], x="importance", y="feature", orientation="h", error_x="std",
                 title="Permutation importance (drop in AUC)")
    fig.update_traces(marker_color="#257de0")
    fig.update_layout(height=380)
    c2.plotly_chart(fig, width="stretch")

# ---- products ----------------------------------------------------------------
with tabs[2]:
    p = t["products"]
    c1, c2 = st.columns(2)
    top = p.nlargest(10, "Revenue")
    fig = px.bar(top[::-1], x="Revenue", y="Description", orientation="h", title="Top 10 products by revenue")
    fig.update_traces(marker_color="#257de0")
    fig.update_layout(height=420, xaxis_tickprefix="£")
    c1.plotly_chart(fig, width="stretch")
    cat = t["category_summary"]
    fig = px.bar(cat[::-1], x="Revenue", y="Category", orientation="h",
                 title="Revenue by inferred category", hover_data={"RevenueShare": ":.1%"})
    fig.update_traces(marker_color="#00b894")
    fig.update_layout(height=420, xaxis_tickprefix="£")
    c2.plotly_chart(fig, width="stretch")
    pb = t["price_bands"]
    c1, c2 = st.columns(2)
    fig = px.bar(pb, x="PriceBand", y="MedianQtyPerLine", title="Median units per order line by unit price")
    fig.update_traces(marker_color="#257de0")
    c1.plotly_chart(fig, width="stretch")
    fig = px.bar(pb, x="PriceBand", y="RevenueShare", title="Share of revenue by unit price")
    fig.update_traces(marker_color="#00b894")
    fig.update_layout(yaxis_tickformat=".0%")
    c2.plotly_chart(fig, width="stretch")
    st.subheader("Pricing anomalies (same product, very different prices)")
    st.dataframe(t["pricing_anomalies"][["StockCode", "Description", "Orders", "MinPrice", "MedianPrice",
                                         "MaxPrice", "Revenue"]].head(25), width="stretch")

# ---- trend -------------------------------------------------------------------
with tabs[3]:
    w = t["weekly_revenue"].rename(columns={"InvoiceDate": "Week"})
    fb = t["forecast_backtest"].rename(columns={"InvoiceDate": "Week"})
    best = M["forecast"]["best_model"]
    fig = go.Figure()
    fig.add_scatter(x=w["Week"], y=w["Revenue"], name="Actual", line_color="#666666")
    fig.add_scatter(x=fb["Week"], y=fb[best], name=f"Back-test: {best}",
                    line=dict(color="#f47230", dash="dash"))
    fig.update_layout(title="Weekly revenue and 12-week hold-out back-test", height=420,
                      yaxis_tickprefix="£", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(t["forecast_backtest_metrics"].set_index(t["forecast_backtest_metrics"].columns[0])
                 .style.format({"RMSE": "£{:,.0f}", "MAE": "£{:,.0f}", "MAPE": "{:.1%}"}),
                 width="stretch")
    st.info("With only 12 months of history the Q4 peak cannot be learned; every model "
            "under-forecasts Sep-Dec. Adding the 2009-10 year (UCI 'Online Retail II') would "
            "enable a seasonal model.")

# ---- target lists ------------------------------------------------------------
with tabs[4]:
    st.write("Customer lists for campaigns, ranked by predicted value × churn risk.")
    lst = view.assign(ValueAtRisk=view["CLV_pred"] * view["churn_risk"]).sort_values(
        "ValueAtRisk", ascending=False)
    cols = ["CustomerID", "Segment", "Country", "Recency", "Frequency", "Monetary", "CLV_pred",
            "churn_risk", "ValueAtRisk"]
    st.dataframe(lst[cols].head(200).style.format({"Monetary": "£{:,.0f}", "CLV_pred": "£{:,.0f}",
                                                   "ValueAtRisk": "£{:,.0f}", "churn_risk": "{:.0%}"}),
                 width="stretch")
    st.download_button("Download full list (CSV)", lst[cols].to_csv(index=False),
                       file_name="target_customers.csv")
