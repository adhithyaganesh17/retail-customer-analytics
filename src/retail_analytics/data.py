"""Data acquisition and cleaning.

Source: UCI Machine Learning Repository, "Online Retail" (id=352), D. Chen (2015),
licensed CC BY 4.0. https://doi.org/10.24432/C5BW33
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

EXPECTED_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity",
                    "InvoiceDate", "UnitPrice", "CustomerID", "Country"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(path: str | None = None) -> pd.DataFrame:
    """Load the raw transactions.

    Order of preference: explicit ``path`` -> a known file in ``data/raw`` ->
    download with ``ucimlrepo.fetch_ucirepo(id=352)``.
    """
    candidates = [path] if path else [config.DATA_RAW / n for n in config.RAW_FILENAMES]
    for p in candidates:
        if p is not None and pd.io.common.file_exists(str(p)):
            log.info("Loading raw data from %s", p)
            p = str(p)
            df = pd.read_csv(p, encoding="ISO-8859-1") if p.endswith(".csv") \
                else pd.read_excel(p, dtype={"InvoiceNo": str, "StockCode": str})
            return _standardise(df)

    log.info("No local file found - downloading with ucimlrepo (id=352)")
    from ucimlrepo import fetch_ucirepo  # imported lazily: optional dependency
    ds = fetch_ucirepo(id=352)
    df = pd.concat([ds.data.ids, ds.data.features], axis=1) if ds.data.ids is not None \
        else ds.data.original
    df = _standardise(df)
    df.to_csv(config.DATA_RAW / "online_retail.csv", index=False)
    return df


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")
    df = df[EXPECTED_COLUMNS].copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].astype("string").str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Quantity"] = pd.to_numeric(df["Quantity"]).astype(int)
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"]).astype(float)
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce").astype("Int64")
    return df


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
@dataclass
class CleaningReport:
    steps: list[dict] = field(default_factory=list)

    def add(self, step: str, before: int, after: int, note: str = "") -> None:
        self.steps.append({"step": step, "rows_before": before, "rows_after": after,
                           "rows_removed": before - after, "note": note})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


def profile_raw(df: pd.DataFrame) -> dict:
    """Data-quality profile of the raw file (reported before any cleaning)."""
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "date_min": str(df["InvoiceDate"].min()),
        "date_max": str(df["InvoiceDate"].max()),
        "missing_customer_id": int(df["CustomerID"].isna().sum()),
        "missing_description": int(df["Description"].isna().sum()),
        "cancellation_rows": int(df["InvoiceNo"].str.startswith("C").sum()),
        "negative_quantity_rows": int((df["Quantity"] < 0).sum()),
        "non_positive_price_rows": int((df["UnitPrice"] <= 0).sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "unique_invoices": int(df["InvoiceNo"].nunique()),
        "unique_customers": int(df["CustomerID"].nunique()),
        "unique_products": int(df["StockCode"].nunique()),
        "countries": int(df["Country"].nunique()),
    }


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, CleaningReport]:
    """Return (sales, returns, report).

    ``sales``   - valid merchandise purchase lines with Revenue.
    ``returns`` - cancellation / negative-quantity lines kept for analysis of returns.
    """
    rep = CleaningReport()
    d = df.copy()

    n = len(d)
    d = d.drop_duplicates()
    rep.add("Drop exact duplicate rows", n, len(d))

    n = len(d)
    d = d[d["CustomerID"].notna()]
    rep.add("Drop rows without CustomerID", n, len(d),
            "Customer-level analysis needs an identifier")

    is_return = d["InvoiceNo"].str.startswith("C") | (d["Quantity"] < 0)
    returns = d[is_return].copy()
    n = len(d)
    d = d[~is_return]
    rep.add("Separate cancellations/returns (InvoiceNo 'C*' or Quantity<0)", n, len(d),
            f"{len(returns):,} lines kept in a separate returns table")

    n = len(d)
    d = d[d["UnitPrice"] > 0]
    rep.add("Drop zero/negative UnitPrice", n, len(d), "Free samples / adjustments")

    n = len(d)
    d = d[~d["StockCode"].isin(config.NON_PRODUCT_CODES)]
    rep.add("Drop non-merchandise stock codes", n, len(d),
            "Postage, manual adjustments, bank/Amazon fees, samples")

    # A purchase line that was later cancelled in full (same customer, product and
    # quantity) did not generate revenue. This also removes the dataset's two
    # extreme one-off orders (80,995 and 74,215 units) that were reversed.
    n = len(d)
    canc = returns.assign(Quantity=-returns["Quantity"])[
        ["CustomerID", "StockCode", "Quantity"]].drop_duplicates()
    canc["_cancelled"] = True
    d = d.merge(canc, on=["CustomerID", "StockCode", "Quantity"], how="left")
    reversed_mask = d["_cancelled"].fillna(False).astype(bool) & (d["Quantity"] >= 1000)
    dropped = d.loc[reversed_mask, ["CustomerID", "StockCode", "Quantity"]]
    d = d[~reversed_mask].drop(columns="_cancelled")
    # flag the matching cancellation lines so they are not counted as genuine returns
    key = returns["CustomerID"].astype(str) + "|" + returns["StockCode"] + "|" + (-returns["Quantity"]).astype(str)
    dkey = dropped["CustomerID"].astype(str) + "|" + dropped["StockCode"] + "|" + dropped["Quantity"].astype(str)
    returns["OffsetsRemovedBulkOrder"] = key.isin(set(dkey))
    rep.add("Drop bulk lines (>=1,000 units) fully reversed by a cancellation", n, len(d),
            "Prevents phantom revenue from reversed mega-orders")

    d["CustomerID"] = d["CustomerID"].astype(int)
    d["Revenue"] = d["Quantity"] * d["UnitPrice"]
    d["InvoiceMonth"] = d["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    d = d.sort_values("InvoiceDate").reset_index(drop=True)

    returns["CustomerID"] = returns["CustomerID"].astype(int)
    returns["Revenue"] = returns["Quantity"] * returns["UnitPrice"]

    validate_sales(d)
    return d, returns.reset_index(drop=True), rep


def validate_sales(d: pd.DataFrame) -> None:
    """Assertions every cleaned sales table must satisfy."""
    assert d["CustomerID"].notna().all(), "missing CustomerID after cleaning"
    assert (d["Quantity"] > 0).all(), "non-positive quantity after cleaning"
    assert (d["UnitPrice"] > 0).all(), "non-positive price after cleaning"
    assert not d["InvoiceNo"].str.startswith("C").any(), "cancellations remain"
    assert np.allclose(d["Revenue"], d["Quantity"] * d["UnitPrice"]), "revenue mismatch"


def build_star_schema(sales: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Fact_Sales + Dim_Customer + Dim_Product tables (for SQL/BI tools)."""
    fact = sales[["InvoiceNo", "InvoiceDate", "CustomerID", "StockCode",
                  "Quantity", "UnitPrice", "Revenue"]]
    dim_c = (sales.groupby("CustomerID")
             .agg(Country=("Country", lambda s: s.mode().iat[0]),
                  FirstPurchase=("InvoiceDate", "min"),
                  LastPurchase=("InvoiceDate", "max"))
             .reset_index())
    dim_p = (sales.groupby("StockCode")
             .agg(Description=("Description", lambda s: s.dropna().mode().iat[0]
                               if s.notna().any() else None),
                  MedianPrice=("UnitPrice", "median"))
             .reset_index())
    return {"fact_sales": fact, "dim_customer": dim_c, "dim_product": dim_p}
