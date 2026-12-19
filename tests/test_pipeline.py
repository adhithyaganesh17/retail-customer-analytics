"""Unit tests on small hand-built fixtures + integrity checks on the real outputs.

Run:  pytest -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_analytics import clv, data, products, retention, segmentation  # noqa: E402


def _row(inv, code, qty, date, price, cust, country="United Kingdom", desc="ITEM"):
    return {"InvoiceNo": inv, "StockCode": code, "Description": desc, "Quantity": qty,
            "InvoiceDate": pd.Timestamp(date), "UnitPrice": price, "CustomerID": cust,
            "Country": country}


@pytest.fixture
def raw():
    rows = [
        _row("1001", "85123A", 2, "2011-01-05 10:00", 3.0, 1),
        _row("1001", "85123A", 2, "2011-01-05 10:00", 3.0, 1),       # exact duplicate
        _row("1002", "22423", 1, "2011-02-10 11:00", 10.0, 1),
        _row("1003", "85123A", 5, "2011-03-01 09:00", 2.0, 2),
        _row("C1004", "85123A", -1, "2011-03-02 09:00", 2.0, 2),      # cancellation
        _row("1005", "POST", 1, "2011-03-03 09:00", 18.0, 2),    # postage
        _row("1006", "21212", 3, "2011-03-04 09:00", 0.0, 3),        # zero price
        _row("1007", "85123A", 1, "2011-03-05 09:00", 3.0, None),     # no customer
        _row("1008", "84077", 5000, "2011-04-01 09:00", 1.0, 4),     # bulk order ...
        _row("C1009", "84077", -5000, "2011-04-01 09:05", 1.0, 4),   # ... reversed
        _row("1010", "22423", 4, "2011-06-01 12:00", 10.0, 3),
    ]
    return data._standardise(pd.DataFrame(rows))


def test_cleaning_rules(raw):
    sales, returns, rep = data.clean(raw)
    assert len(sales) == 4                                   # 1001, 1002, 1003, 1010
    assert set(sales["InvoiceNo"]) == {"1001", "1002", "1003", "1010"}
    assert not sales["InvoiceNo"].str.startswith("C").any()
    assert (sales["UnitPrice"] > 0).all() and (sales["Quantity"] > 0).all()
    assert "POST" not in set(sales["StockCode"])
    assert len(returns) == 2
    assert returns["OffsetsRemovedBulkOrder"].sum() == 1     # the 5000-unit reversal
    assert rep.to_frame()["rows_removed"].sum() == len(raw) - len(sales)


def test_revenue_computation(raw):
    sales, _, _ = data.clean(raw)
    assert np.isclose(sales["Revenue"].sum(), 2 * 3 + 1 * 10 + 5 * 2 + 4 * 10)


def test_rfm_values(raw):
    sales, _, _ = data.clean(raw)
    rfm = segmentation.compute_rfm(sales, snapshot=pd.Timestamp("2011-07-01"))
    assert rfm.loc[1, "Frequency"] == 2
    assert np.isclose(rfm.loc[1, "Monetary"], 16.0)
    assert rfm.loc[3, "Recency"] == (pd.Timestamp("2011-07-01") - pd.Timestamp("2011-06-01 12:00")).days


@pytest.mark.parametrize("r,fm,expected", [
    (5, 5, "Champions"), (4, 4, "Champions"), (3, 3, "Loyal"), (5, 3, "Loyal"),
    (5, 1, "Promising"), (3, 2, "Need Attention"), (1, 4, "At Risk"), (2, 1, "Hibernating"),
])
def test_segment_grid(r, fm, expected):
    assert segmentation.assign_segment(r, fm) == expected


def test_segment_grid_is_total():
    for r in range(1, 6):
        for fm in range(1, 6):
            assert segmentation.assign_segment(r, fm) in {
                "Champions", "Loyal", "Promising", "Need Attention", "At Risk", "Hibernating"}


def test_bgnbd_recovers_parameters():
    """Simulate from known BG/NBD parameters and check the fit recovers them."""
    rng = np.random.default_rng(0)
    r, al, a, b, n = 0.8, 10.0, 0.6, 3.0, 3000
    lam, p, T = rng.gamma(r, 1 / al, n), rng.beta(a, b, n), rng.uniform(10, 52, n)
    x, tx = np.zeros(n), np.zeros(n)
    for i in range(n):
        t = 0.0
        while True:
            t += rng.exponential(1 / lam[i])
            if t > T[i]:
                break
            x[i] += 1
            tx[i] = t
            if rng.random() < p[i]:
                break
    m = clv.BGNBD().fit(x, tx, T)
    assert abs(m.r - r) / r < 0.15 and abs(m.alpha - al) / al < 0.15
    assert abs(m.a / (m.a + m.b) - a / (a + b)) < 0.05
    assert np.all(m.p_alive(x, tx, T) <= 1)
    assert np.all(m.expected_purchases(10, x, tx, T) >= 0)


def test_gamma_gamma_shrinks_towards_mean():
    gg = clv.GammaGamma(p=2.0, q=3.0, v=200.0)
    pop = gg.p * gg.v / (gg.q - 1)
    e1, e20 = gg.expected_spend([1, 20], [1000, 1000])
    assert pop < e1 < e20 < 1000          # more purchases -> trust own mean more


def test_cohort_matrix_shape():
    rows = [_row(str(1000 + i), "85123A", 1, f"2011-{m:02d}-10", 1.0, c)
            for i, (m, c) in enumerate([(1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (3, 3), (4, 1)])]
    sales, _, _ = data.clean(data._standardise(pd.DataFrame(rows)))
    counts, ret = retention.cohort_matrix(sales)   # month 4 dropped as the partial final month
    assert list(counts.index) == ["2011-01", "2011-02"]
    assert ret.loc["2011-01", 0] == 1.0
    assert np.isclose(ret.loc["2011-01", 1], 0.5)  # customer 1 returned in Feb, customer 2 did not


def test_categorise():
    s = pd.Series(["JUMBO BAG RED RETROSPOT", "WHITE HANGING HEART T-LIGHT HOLDER",
                   "CHRISTMAS PUDDING TRINKET POT", "MYSTERY THING"])
    assert list(products.categorise(s)) == [
        "Bags & Storage", "Lighting & Candles", "Christmas & Seasonal", "Other"]


# --------------------------------------------------------------------------- #
# Integrity checks on the real pipeline outputs (skipped if not yet generated)
# --------------------------------------------------------------------------- #
METRICS = ROOT / "outputs" / "metrics.json"


@pytest.mark.skipif(not METRICS.exists(), reason="run scripts/run_pipeline.py first")
def test_outputs_are_consistent():
    M = json.loads(METRICS.read_text())
    assert M["raw_profile"]["rows"] == 541909
    seg = pd.read_csv(ROOT / "outputs" / "tables" / "segment_summary.csv")
    assert seg["Customers"].sum() == M["clean"]["customers"]
    assert np.isclose(seg["Revenue"].sum(), M["eda"]["total_revenue"])
    assert np.isclose(seg["RevenueShare"].sum(), 1.0)
    conc = M["rfm"]["concentration"]
    assert all(a["RevenueShare"] <= b["RevenueShare"] for a, b in zip(conc, conc[1:]))
    monthly = sum(M["eda"]["monthly_revenue"].values())
    assert np.isclose(monthly, M["eda"]["total_revenue"])
    assert 0.5 < M["churn"]["metrics"]["Logistic Regression"]["test_auc"] <= 1.0
