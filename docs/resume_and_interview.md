# Resume bullets & interview notes

All figures come from `outputs/metrics.json`.

## Resume entry

**Retail Customer Value & Retention Analytics** | Python, pandas, scikit-learn, SciPy, statsmodels, SQLite, Streamlit
*github.com/adhithyaganesh17/retail-customer-analytics*

- Built a reproducible pipeline over **541,909** UCI retail transactions. Cleaning rules (cancellations, reversed bulk orders, non-merchandise codes) removed about £245K of phantom revenue, and 17 pytest checks cover the cleaning and modelling steps.
- Segmented **4,333** customers with RFM, validated against K-means. Found that the top 10% drive **60%** of £8.46M revenue and that "Champions" (27% of customers) drive **70%**.
- Implemented **BG/NBD + Gamma-Gamma** CLV models from the original papers in SciPy (parameter recovery tested on simulated data). Predictions reached 0.80 customer-level correlation in a 90-day hold-out.
- Trained a leakage-free churn model (logistic regression, **AUC 0.74**, 77% recall). It flagged **404** high-value at-risk customers holding **£528K** of predicted 12-month value.
- Ran cohort retention (23.5% month-1 retention), price-demand and pricing-anomaly analysis (214 products), and forecast back-tests. Delivered a Streamlit dashboard and an executive report with formula-based revenue scenarios (e.g. £55K from 10% At-Risk reactivation).

**One-line version:** Customer value & retention analytics on 542K retail transactions: RFM segmentation, BG/NBD CLV and a churn model (AUC 0.74) that identified £528K of at-risk customer value, delivered as a Streamlit dashboard.

## 60-second pitch

"I took a year of transactions from a UK online gift retailer and asked which customers to invest in, and how. After cleaning, 4,333 customers remained. Revenue turned out to be very concentrated: 10% of customers bring in 60% of it. I segmented customers with RFM, then estimated forward-looking lifetime value with BG/NBD and Gamma-Gamma models, which I implemented myself in SciPy. The biggest problem was retention after the first order: only 23% come back the next month. I built a churn model with no data leakage, AUC 0.74, and combined it with CLV to rank customers by value at risk. That gave marketing a list of 404 customers worth £528K. I was also clear about the limits: with one year of data the dropout part of BG/NBD can't be estimated and no model learns the Christmas peak, so I recommended adding the 2009–10 data."

## Questions you should be ready for

- **Why did BG/NBD's dropout parameter collapse?** The likelihood is flat in *a* and *b* with only 12 months of data. Purchase rates rise in Q4, which looks like "nobody drops out". I showed this with a profile-likelihood check and the hold-out table, and I use CLV for ranking only.
- **How did you avoid leakage in the churn model?** Every feature is computed from transactions before 11 Sep 2011. The label is activity after that date. Model selection used CV on the training split only.
- **Why rule-based RFM segments instead of K-means?** Each rule-based segment maps to a clear business action. K-means (silhouette 0.34, ARI 0.44 against the rules) confirms the same structure.
- **Why not report profit?** There is no cost data. All impacts are revenue, and the scenario levers are explicit assumptions to test with an A/B experiment.
- **Why did a naive model win the forecast?** The test window is the Q4 surge. Models fitted on Jan–Sep can't see seasonality that appears only once in the data.
