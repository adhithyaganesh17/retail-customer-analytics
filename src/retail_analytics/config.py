"""Project-wide configuration: paths, constants and modelling assumptions.

Every assumption that affects a reported number lives here so it can be
reviewed (and changed) in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"

RAW_FILENAMES = ["Online Retail.xlsx", "online_retail.xlsx", "Online_Retail.xlsx",
                 "online_retail.csv", "Online Retail.csv"]

RANDOM_STATE = 42

# Stock codes that are not merchandise (postage, fees, manual adjustments, samples ...)
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "m", "D", "C2", "BANK CHARGES", "AMAZONFEE", "CRUK",
    "PADS", "S", "B", "ADJUST", "ADJUST2", "TEST001", "TEST002",
}

# --- Churn / CLV assumptions -------------------------------------------------
CHURN_WINDOW_DAYS = 90          # "churned" = no purchase in the final 90 days
CLV_HORIZON_MONTHS = 12         # predictive CLV horizon
ANNUAL_DISCOUNT_RATE = 0.10     # used to discount future revenue in CLV
RFM_SEGMENT_ORDER = [
    "Champions", "Loyal", "Promising", "Need Attention", "At Risk", "Hibernating",
]

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)
