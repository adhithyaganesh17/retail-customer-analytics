# Retail Customer Value & Retention Analytics

End-to-end customer analytics for a UK online gift retailer: **cleaning → EDA → RFM segmentation → predictive CLV (BG/NBD × Gamma-Gamma) → cohort retention → churn model → product & pricing analysis → forecasting → Streamlit dashboard → executive report.**

Built on the public [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (541,909 transactions, Dec 2010 – Dec 2011). Every number in the report is computed by the pipeline and saved to `outputs/metrics.json`.

## Headline results

| Question | Answer (from the data) |
|---|---|
| Who drives revenue? | Top 10% of customers → **60.2%** of £8.46M revenue; *Champions* (27% of customers) → **69.7%** |
| What is a customer worth? | Predicted 12-month CLV: **£4,459** per Champion vs £470 per Hibernating customer |
| How good is retention? | Only **23.5%** of new customers buy again the next month; 34.7% buy once and never return |
| Can we predict churn? | Logistic regression, **AUC 0.74** (5-fold CV 0.747 ± 0.010), 77% recall on 90-day churn |
| Where is the value at risk? | **404** customers with ≥50% churn risk and above-median CLV hold **£528K** of predicted value |
| Which products matter? | **22%** of products make 80% of revenue; items under £3 make **61%** of revenue |
| Can we forecast? | Not reliably with one year of data: best back-test MAPE **31.5%** (Q4 peak not learnable) |

Full write-up: [`docs/executive_report.md`](docs/executive_report.md) · Walkthrough: [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)

![Segments](outputs/figures/04_segment_share.png)
![Cohorts](outputs/figures/07_cohort_retention.png)

## Repository structure

```
retail-customer-analytics/
├── data/
│   ├── raw/                  # Online Retail.xlsx goes here (not committed)
│   └── processed/            # cleaned parquet tables + retail.db (SQLite star schema)
├── src/retail_analytics/
│   ├── config.py             # paths and every modelling assumption in one place
│   ├── data.py               # load, profile, clean, star schema
│   ├── segmentation.py       # RFM, rule-based segments, K-means validation
│   ├── clv.py                # BG/NBD + Gamma-Gamma (scipy implementation) + hold-out check
│   ├── retention.py          # cohort matrix, retention KPIs, churn dataset & models
│   ├── products.py           # product table, categories, price-demand, anomalies, returns
│   ├── forecasting.py        # weekly series, back-test, forward forecast
│   └── viz.py                # report figures
├── scripts/run_pipeline.py   # runs everything → outputs/
├── dashboard/app.py          # Streamlit dashboard
├── notebooks/analysis.ipynb  # executed step-by-step walkthrough
├── tests/test_pipeline.py    # 17 unit + integrity tests (pytest)
├── outputs/
│   ├── figures/              # 12 PNG figures
│   ├── tables/               # every table in the report (CSV)
│   └── metrics.json          # every headline number in the report
└── docs/
    ├── executive_report.md
    └── resume_and_interview.md
```

## How to run

```bash
# 1. Environment (Python 3.10+)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Data: either put the file at data/raw/Online Retail.xlsx
#    (download from https://archive.ics.uci.edu/dataset/352/online+retail),
#    or let the pipeline fetch it with ucimlrepo.fetch_ucirepo(id=352).

# 3. Run the pipeline (about 45 s the first time, then about 15 s from the parquet cache)
python scripts/run_pipeline.py

# 4. Tests
pytest -q

# 5. Dashboard
streamlit run dashboard/app.py
```

The pipeline is deterministic (`RANDOM_STATE = 42`), so re-running it reproduces the same numbers.

## Methods in brief

- **Cleaning:** remove duplicates, rows with no CustomerID (24.9% of raw), cancellations and returns (kept in a separate table), zero prices, non-merchandise codes (postage, fees), and bulk orders that were fully reversed. Each step is logged with row counts in `outputs/tables/cleaning_log.csv`, and the cleaned table is checked with assertions.
- **RFM:** quintile scores. R and the combined F/M score map onto six segments: Champions, Loyal, Promising, Need Attention, At Risk, Hibernating. K-means on log-scaled RFM (elbow + silhouette) is used as an independent check (ARI 0.44).
- **CLV:** BG/NBD and Gamma-Gamma written from the original papers with `scipy.optimize`. Parameter recovery is unit-tested on simulated data. There is a 90-day hold-out check, and future revenue is discounted at 10% a year.
- **Churn:** label = no purchase in the final 90 days. Features come only from the period before the cutoff, so nothing leaks from the label window. Logistic regression and gradient boosting are compared; the model is selected on 5-fold CV AUC, and permutation importance explains it.
- **Forecasting:** weekly revenue with a time-ordered 12-week hold-out. Naive, moving average, damped Holt and an AIC-selected ARIMA are compared.

## Limitations

There is no cost data, so values are revenue, not margin. The data covers only one year, which limits seasonality modelling and BG/NBD dropout estimation. Wholesale and retail buyers are mixed together. Product categories come from keyword rules. See §8 of the report.

## Data licence

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw data is not redistributed in this repository.
