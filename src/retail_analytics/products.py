"""Product, category and pricing analysis."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Keyword -> category. First match wins, so more specific rules come first.
CATEGORY_RULES: list[tuple[str, str]] = [
    (r"CHRISTMAS|XMAS|ADVENT|SANTA|REINDEER|SNOWFLAKE", "Christmas & Seasonal"),
    (r"EASTER|HALLOWEEN", "Christmas & Seasonal"),
    (r"T-LIGHT|TLIGHT|CANDLE|LANTERN|LIGHT|LAMP|NIGHT LIGHT", "Lighting & Candles"),
    (r"\bBAG\b|BAGS|JUMBO|SHOPPER|TOTE|PURSE|LUNCH BOX", "Bags & Storage"),
    (r"BOX|TIN|STORAGE|JAR|BASKET|HOLDER|DRAWER|CASE", "Bags & Storage"),
    (r"MUG|CUP|SAUCER|PLATE|BOWL|TEAPOT|BEAKER|GLASS|TUMBLER|JUG|BOTTLE", "Tableware & Drinkware"),
    (r"CAKE|BAKING|CUTLER|SPOON|APRON|OVEN|KITCHEN|TEA TOWEL|NAPKIN|PANTRY|JAM|BREAD BIN|COOKIE CUTTER|TEA SET|TEA,COFFEE|RECIPE|PEGS", "Kitchen & Baking"),
    (r"CARD|WRAP|PAPER|NOTEBOOK|PEN|PENCIL|STICKER|ENVELOPE|DIARY|CALENDAR|TAPE|RIBBON", "Stationery & Wrapping"),
    (r"PARTY|BUNTING|BALLOON|GARLAND|BANNER|DECORATION|CONFETTI", "Party & Decorations"),
    (r"FRAME|CLOCK|SIGN|MIRROR|CUSHION|DOORMAT|WALL|HOOK|COAT RACK|ORNAMENT|VASE|DOORSTOP|WICKER|BOARD|CABINET|CHEST|BUILDING BLOCK|HEART|BELLS|METAL", "Home Decor"),
    (r"TOY|GAME|DOLL|PLAYHOUSE|SPACEBOY|DOMINOES|JIGSAW|SKITTLES|PUPPET|CHILDREN|KIDS|PAINT SET|FELTCRAFT|SKIPPING|MODELLING|RULER|CRAYON", "Toys & Kids"),
    (r"NECKLACE|BRACELET|EARRING|\bRING\b|HAIR|JEWEL|BROOCH|CHARM|LIP GLOSS|PARASOL|FAN\b|SEWING|TISSUES", "Jewellery & Accessories"),
    (r"GARDEN|PLANT|WATERING|BIRD|FLOWER POT|HERB", "Garden"),
    (r"HOT WATER BOTTLE|HOTTIE|HAND WARMER|BLANKET|SCARF|UMBRELLA|GLOVES|SLIPPER|PONCHO", "Comfort & Textiles"),
]


def categorise(desc: pd.Series) -> pd.Series:
    d = desc.fillna("").str.upper()
    out = pd.Series("Other", index=desc.index)
    assigned = pd.Series(False, index=desc.index)
    for pat, cat in CATEGORY_RULES:
        m = d.str.contains(pat, regex=True) & ~assigned
        out[m] = cat
        assigned |= m
    return out


def product_table(sales: pd.DataFrame) -> pd.DataFrame:
    g = sales.groupby("StockCode")
    t = pd.DataFrame({
        "Description": g["Description"].agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else ""),
        "Revenue": g["Revenue"].sum(),
        "Units": g["Quantity"].sum(),
        "Orders": g["InvoiceNo"].nunique(),
        "Customers": g["CustomerID"].nunique(),
        "MedianPrice": g["UnitPrice"].median(),
        "MinPrice": g["UnitPrice"].min(),
        "MaxPrice": g["UnitPrice"].max(),
        "PriceCV": g["UnitPrice"].std() / g["UnitPrice"].mean(),
    })
    t["Category"] = categorise(t["Description"])
    return t.sort_values("Revenue", ascending=False)


def pareto(products: pd.DataFrame, threshold: float = 0.8) -> dict:
    cum = products["Revenue"].sort_values(ascending=False).cumsum() / products["Revenue"].sum()
    n = int((cum < threshold).sum() + 1)
    return {"products_for_80pct_revenue": n, "total_products": int(len(products)),
            "share_of_products": n / len(products)}


def price_demand(sales: pd.DataFrame, products: pd.DataFrame) -> dict:
    """Does demand fall with price? Line-level price bands + product-level
    Spearman correlation between median price and total units."""
    bins = [0, 1, 2, 3, 5, 10, 20, np.inf]
    labels = ["<£1", "£1-2", "£2-3", "£3-5", "£5-10", "£10-20", "£20+"]
    band = pd.cut(sales["UnitPrice"], bins=bins, labels=labels, right=False)
    bands = (sales.assign(PriceBand=band).groupby("PriceBand", observed=False)
             .agg(Lines=("Quantity", "size"), Units=("Quantity", "sum"),
                  AvgQtyPerLine=("Quantity", "mean"), MedianQtyPerLine=("Quantity", "median"),
                  Revenue=("Revenue", "sum")))
    bands["RevenueShare"] = bands["Revenue"] / bands["Revenue"].sum()
    rho, p = spearmanr(products["MedianPrice"], products["Units"])
    # log-log slope of units on price across products (descriptive, not causal)
    pp = products[(products["Units"] > 0) & (products["MedianPrice"] > 0)]
    slope = np.polyfit(np.log(pp["MedianPrice"]), np.log(pp["Units"]), 1)[0]
    return {"bands": bands, "spearman_rho": float(rho), "spearman_p": float(p),
            "loglog_slope": float(slope)}


def pricing_anomalies(sales: pd.DataFrame, products: pd.DataFrame, min_orders: int = 20) -> pd.DataFrame:
    """Products sold at widely varying prices (max/min ratio >= 3, CV >= 0.5)."""
    a = products[(products["Orders"] >= min_orders)].copy()
    a["MaxMinRatio"] = a["MaxPrice"] / a["MinPrice"]
    return a[(a["MaxMinRatio"] >= 3) & (a["PriceCV"] >= 0.5)].sort_values("Revenue", ascending=False)


def volume_vs_value(products: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """High-volume products that sit low in revenue rank (cheap, high-quantity items)."""
    p = products.copy()
    p["UnitsRank"] = p["Units"].rank(ascending=False)
    p["RevenueRank"] = p["Revenue"].rank(ascending=False)
    top_units = p.nsmallest(top_n, "UnitsRank")
    return top_units[top_units["RevenueRank"] > top_n].sort_values("UnitsRank")


def category_summary(sales: pd.DataFrame) -> pd.DataFrame:
    s = sales.assign(Category=categorise(sales["Description"]))
    c = (s.groupby("Category")
         .agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"),
              Products=("StockCode", "nunique"), Customers=("CustomerID", "nunique"))
         .sort_values("Revenue", ascending=False))
    c["RevenueShare"] = c["Revenue"] / c["Revenue"].sum()
    c["AvgPricePerUnit"] = c["Revenue"] / c["Units"]
    return c


def returns_summary(returns: pd.DataFrame, sales: pd.DataFrame) -> dict:
    r = returns[~returns["StockCode"].isin({"M", "POST", "D", "BANK CHARGES", "AMAZONFEE", "CRUK", "DOT"})]
    if "OffsetsRemovedBulkOrder" in r:
        r = r[~r["OffsetsRemovedBulkOrder"]]
    return {"return_lines": int(len(r)), "returned_value": float(-r["Revenue"].sum()),
            "returned_value_pct_of_sales": float(-r["Revenue"].sum() / sales["Revenue"].sum()),
            "customers_with_returns": int(r["CustomerID"].nunique())}
