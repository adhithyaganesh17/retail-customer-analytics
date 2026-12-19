# Customer Value & Retention: Executive Report

**For:** Marketing Manager and Finance Director · **Data:** UCI Online Retail, 1 Dec 2010 – 9 Dec 2011
**Author:** Adhithya Ganesh K · Every figure below is computed by `scripts/run_pipeline.py` and stored in `outputs/metrics.json`.

---

## Executive summary

1. **Revenue is highly concentrated.** The top 10% of customers (433) generated **60.2%** of the year's £8.46M revenue; the top 20% generated **73.8%**. The 43 largest accounts alone (top 1%) brought in **30.2%**.
2. **Champions carry the business.** The *Champions* segment is 27.0% of customers but **69.7% of revenue**. Its average churn risk is only 14.5%, so the job is to keep it, not to discount to it.
3. **Retention after the first order is weak.** Only **23.5%** of new customers buy again in the following month, and **34.7%** of all customers ordered only once. Customers who make it past the first few months are much stickier: **50.2%** of the December-2010 cohort was still buying in November 2011.
4. **Revenue at risk can be measured.** The churn model (test AUC **0.74**) flags **404 customers** with ≥50% churn risk and above-median predicted value. Together they hold **£528K** of predicted 12-month value.
5. **Demand is volume-driven and cheap.** 80% of revenue comes from 22.0% of products (805 of 3,658). Items under £3 make up **60.6%** of revenue. Buyers take about 12 units per order line below £1 but only one above £20.
6. **Forecasting needs more history.** With only 12 months of data no model learns the Sep–Nov surge (36.3% of annual revenue). The best back-test is a naive baseline with **31.5% MAPE**. Adding the 2009–10 year from UCI *Online Retail II* is the fix.

### Recommended actions, with sized impact (conservative and formula-based)

| # | Action | Who | Sized impact (12 months) |
|---|---|---|---|
| 1 | **Win back "At Risk"**: personalised re-order offer to formerly frequent, high-AOV buyers who have lapsed (median 123 days since the last order) | 538 customers who spent £828K last year | **£28K / £55K / £83K** at 5% / 10% / 15% reactivation (median annualised spend £1,030) |
| 2 | **Second-order programme for new buyers**: triggered offer 2–4 weeks after the first order to lift month-1 retention from 23.5% | *Promising* + *Need Attention* (789 customers, avg churn risk 54–58%) | Test-and-learn. Size it from the A/B result, not from an assumption |
| 3 | **Mid-tier churn reduction**: replenishment reminders and account-manager check-ins for *Loyal* and *Need Attention* | 1,031 customers, £1.22M annualised spend, mean churn risk 41% | Expected revenue at risk is **£311K**. Cutting churn by 10 / 20 / 30% (relative) saves **£31K / £62K / £93K** (0.4–1.1% of revenue) |
| 4 | **Protect Champions without discounting**: VIP service, early access to the Christmas range, account management for the top 1% | 1,170 customers, 69.7% of revenue | Defensive: only 4 Champions are currently high-risk. The value is in not losing the 30% of revenue held by 43 accounts |
| 5 | **Fix price data quality**: 214 high-volume products were sold at prices at least 3× apart (e.g. *Picnic Basket Wicker Small*: £2.00 to £649.50) | Finance / ops | Removes revenue-reporting noise and stops accidental under-charging |
| 6 | **Q4 inventory planning**: plan stock on Sep–Nov ≈ 36% of annual revenue. Don't use a trend-only forecast | Ops / buying | Prevents the systematic under-forecast seen in the back-test |

*Formulas:* (1) customers × reactivation rate × median annualised spend; (3) relative churn reduction × Σ(churn risk × annualised spend). No margin data exists, so impacts are **revenue**, not profit.

---

## 1. Data and cleaning

The raw file has 541,909 invoice lines from 4,372 customers across 38 countries. Cleaning was applied in this order (`outputs/tables/cleaning_log.csv`):

| Step | Rows removed |
|---|---|
| Exact duplicate rows | 5,268 |
| No CustomerID (customer analysis needs an ID) | 135,037 |
| Cancellations / negative quantities (moved to a returns table) | 8,872 |
| Zero price (samples, adjustments) | 40 |
| Non-merchandise codes (postage, fees, manual adjustments) | 1,542 |
| Bulk orders (≥1,000 units) fully reversed by a cancellation | 13 |

**Result:** 391,137 lines (72.2% of raw), 18,399 orders, 4,333 customers, 3,658 products, £8,456,824 revenue. The last rule removes the dataset's two known mega-orders (80,995 and 74,215 units), which were cancelled within 12–16 minutes and would otherwise add about £245K of phantom revenue. Genuine returns total £208.7K (2.5% of sales) across 1,531 customers.

> **Note on the brief.** The UCI page lists no missing values, but 135,080 raw rows (24.9%) have no CustomerID. They are excluded from customer-level work. That makes every customer metric "identified customers only".

## 2. Sales overview

![Monthly revenue](../outputs/figures/01_monthly_revenue.png)

- Average order value is **£459.63** (median £301.60). The average customer placed **4.25** orders (median 2) and spent **£1,951.72** (median £661.32). The mean is far above the median because a small number of large customers, probably wholesalers, skew it.
- The UK accounts for 82.3% of revenue and 90.4% of customers. The largest export markets are the Netherlands (£283.9K), EIRE (£257.0K), Germany (£205.4K), France (£183.8K) and Australia (£138.1K).
- Revenue rises from September to a **£1.14M peak in November 2011**. December 2011 contains only 1–9 Dec.

## 3. Customer segmentation (RFM)

Each customer gets a 1–5 quintile score for Recency (days before 10 Dec 2011), Frequency (orders) and Monetary (spend). The R score and the combined F/M score map onto six segments:

![Segment share](../outputs/figures/04_segment_share.png)

| Segment | Customers | % customers | Revenue | % revenue | Median days since last order | Avg orders | Avg churn risk |
|---|---|---|---|---|---|---|---|
| Champions | 1,170 | 27.0% | £5,890,625 | 69.7% | 11 | 9.7 | 15% |
| Loyal | 641 | 14.8% | £1,091,626 | 12.9% | 42 | 4.1 | 31% |
| Promising | 399 | 9.2% | £125,599 | 1.5% | 18 | 1.5 | 54% |
| Need Attention | 390 | 9.0% | £134,849 | 1.6% | 52 | 1.3 | 58% |
| At Risk | 538 | 12.4% | £828,206 | 9.8% | 123 | 3.6 | 45% |
| Hibernating | 1,195 | 27.6% | £385,918 | 4.6% | 214 | 1.2 | 71% |

**Validation.** K-means on log-scaled, standardised RFM picks k = 4 within the usable 4–6 range (silhouette 0.343). Its clusters line up with the rule-based segments: adjusted Rand index 0.44. Hibernating maps almost entirely to the low-value lapsed cluster (1,181 of 1,195), and Promising to the recent low-frequency cluster (388 of 399). The rule-based segments are kept because each one has a clear business action.

![RFM scatter](../outputs/figures/03_rfm_scatter.png)

## 4. Customer lifetime value

![Concentration](../outputs/figures/05_revenue_concentration.png)

**Historical CLV** (one year's spend) averages £1,952 per customer (median £661).

**Predictive 12-month CLV** combines a BG/NBD model, which forecasts the number of purchases, with a Gamma-Gamma model, which forecasts spend per purchase. Both are implemented from the original papers in `src/retail_analytics/clv.py`, and future revenue is discounted at 10% a year. Results:

- Predicted next-12-month revenue from today's customers is **£8.37M**: mean £1,933 per customer, median £1,009. The top 10% hold **49.4%** of it.
- Champions are worth **£4,459** each over the next year, Loyal £1,742, At Risk £1,195 and Hibernating £470.

![CLV by segment](../outputs/figures/06_clv_by_segment.png)

**Model validation and an honest limitation.** The model was fitted on data up to 11 Sep 2011 and used to predict the next 90 days. Customer-level predictions correlate **0.80** with actual purchase days. In aggregate, though, it **under-predicts by 26%** (3,279 predicted vs 4,459 actual purchase days), because the hold-out window is the Q4 peak. With only 12 months of history the BG/NBD dropout parameter is not identifiable: the fitted per-purchase dropout probability is about 0.05%, so the model effectively behaves as a no-attrition NBD. Use predicted CLV to **rank customers and compare segments**, not as a cash forecast. Churn risk comes from the separate model in §5.

## 5. Retention and churn

![Cohorts](../outputs/figures/07_cohort_retention.png)

- **Month-1 retention is 23.5%** across all cohorts. Month-3 retention is 26.9%, slightly higher, because customers often return a quarter later for seasonal reorders.
- **65.3%** of customers ordered more than once. On average **39.1%** of customers active in one month are active again the next.
- The **December 2010 cohort** (884 customers) is unusually loyal: 32–50% are active every month. It probably includes long-standing customers who appear "new" only because the data starts in December 2010. Later cohorts mostly sit between 15% and 33%, and retention rises into the autumn as seasonal reorders arrive.

**Churn model.** *Churned* means no purchase in the final 90 days (12 Sep – 9 Dec 2011). Features are built only from data before 11 Sep, so the model can't see the label period. The base rate is 43.0% churn among 3,367 customers. The model was selected on 5-fold cross-validated AUC:

| Model | CV AUC | Test AUC | Recall | Precision |
|---|---|---|---|---|
| Logistic regression (selected) | 0.747 ± 0.010 | 0.741 | 76.8% | 59.0% |
| Gradient boosting | 0.733 ± 0.014 | 0.743 | 64.9% | 61.5% |

The strongest predictors, by permutation importance, are **frequency, product breadth (unique products bought), spend, recency and number of returns**. Customers who return items churn *less*: returns go with active, engaged accounts. Customers who buy across more products are less likely to leave, which makes cross-sell a retention lever as well as a revenue lever.

![Churn importance](../outputs/figures/08_churn_importance.png)

## 6. Products and pricing

| Top 5 by revenue | Revenue | Top 5 by units | Units |
|---|---|---|---|
| Regency Cakestand 3 Tier | £142,265 | World War 2 Gliders Asstd Designs | 54,319 |
| White Hanging Heart T-Light Holder | £90,994 | Popcorn Holder | 49,160 |
| Jumbo Bag Red Retrospot | £85,041 | Jumbo Bag Red Retrospot | 46,078 |
| Party Bunting | £68,785 | Assorted Colour Bird Ornament | 35,263 |
| Assorted Colour Bird Ornament | £56,413 | Pack of 72 Retrospot Cake Cases | 33,670 |

- **Volume ≠ value.** The best-selling item by units (WW2 Gliders, £0.29 each) brought in only £13,558, less than a tenth of the Regency Cakestand's revenue. Low-price, high-volume items are good basket fillers, but they aren't where the revenue is.
- **Price and demand.** Across products, median price and units sold are negatively correlated (Spearman ρ = −0.34). Median units per order line fall from 12 below £1 to 1 above £20. The £1–2 band alone accounts for 29.3% of revenue. This is descriptive, not a price-elasticity estimate.
- **Categories** (inferred from product descriptions with keyword rules, 94% of revenue classified): Bags & Storage 28.7%, Home Decor 19.9%, Kitchen & Baking 9.3%, Tableware 9.0%, Lighting & Candles 8.5%.
- **Pricing anomalies.** 214 products with at least 20 orders were sold at prices 3× or more apart, with a coefficient of variation ≥ 0.5. Some of this is normal wholesale tiering. Outliers like a £649.50 picnic basket look like keying errors and should be audited.

![Price vs demand](../outputs/figures/11_price_vs_demand.png)

## 7. Forecasting

Weekly revenue (52 complete weeks) was split in time order: the last 12 weeks (from 18 Sep 2011) were held out.

| Model | RMSE | MAPE |
|---|---|---|
| Naive (last week) | £86,877 | 31.5% |
| ARIMA(2,1,1), chosen by AIC | £101,051 | 37.3% |
| 4-week moving average | £103,086 | 38.7% |
| Holt, damped trend | £104,313 | 39.2% |

![Forecast](../outputs/figures/12_forecast.png)

Every model under-forecasts the Q4 surge, because one year of data contains only one Christmas season to learn from. **Recommendation:** load UCI *Online Retail II* (Dec 2009 – Dec 2011, same retailer) and refit a seasonal model before using forecasts for inventory.

## 8. Assumptions and limitations

- **Revenue, not profit.** No cost data exists, so all values are revenue.
- **Identified customers only.** 24.9% of raw lines have no CustomerID.
- **One year of history.** This limits seasonality modelling and BG/NBD dropout estimation.
- **Mixed customer base.** Wholesalers and consumers are mixed together: 4.1% of customers have AOV above £1,000. A B2B/B2C flag would sharpen the segments.
- **Rough categories.** Categories come from keyword rules on product descriptions and are approximate.
- **Scenario levers are assumptions.** The 5–30% uplift levers are choices to be tested in a controlled experiment, not predictions.

## 9. Suggested experiments

1. **At-Risk win-back A/B test.** Randomly hold out 20% of the 538 customers. Measure 60-day reactivation rate and revenue per customer against the control.
2. **Second-order trigger.** Send new customers an offer 14 days after their first order versus no offer. The primary metric is month-1 retention, currently 23.5%.
3. **Cross-sell recommendations** for Loyal customers buying from a narrow range of products. Product breadth is a top churn predictor. Measure distinct products bought and 90-day churn.

---
*Data: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33, CC BY 4.0.*
