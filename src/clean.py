"""Cleaning & validation layer: raw CSV extracts -> typed, de-duplicated, standardised parquet.

Every fix is logged to outputs/tables/data_quality_report.csv so the cleaning is auditable.
"""
import numpy as np
import pandas as pd

from .config import RAW, PROCESSED, TABLES, CATEGORIES

CITY_FIX = {"bombay": "Mumbai", "mumbai": "Mumbai", "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
            "blr": "Bengaluru", "new delhi": "Delhi", "delhi": "Delhi", "calcutta": "Kolkata", "kolkata": "Kolkata",
            "madras": "Chennai", "chennai": "Chennai", "mysore": "Mysuru", "banaras": "Varanasi", "varanasi": "Varanasi"}
PAY_FIX = {"upi": "UPI", "cash on delivery": "COD", "cod": "COD", "credit_card": "Credit Card",
           "credit card": "Credit Card", "debit card": "Debit Card", "netbanking": "Net Banking",
           "net banking": "Net Banking", "wallet": "Wallet", "cash": "Cash"}
GENDER_FIX = {"m": "Male", "male": "Male", "f": "Female", "female": "Female", "other": "Other"}
CAT_FIX = {c.lower(): c for c in CATEGORIES}


class DQ:
    def __init__(self):
        self.rows = []

    def log(self, table, check, n, action):
        self.rows.append({"table": table, "check": check, "rows_affected": int(n), "action": action})


def _customers(dq, cities):
    c = pd.read_csv(RAW / "customers.csv", dtype={"signup_date": str, "city": str, "gender": str, "loyalty_member": str})
    n = len(c); c = c.drop_duplicates()
    dq.log("customers", "exact duplicate rows", n - len(c), "dropped")
    n = len(c); c = c.drop_duplicates("customer_id")
    dq.log("customers", "duplicate customer_id", n - len(c), "kept first record")
    iso = pd.to_datetime(c.signup_date, format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(c.signup_date, format="%d/%m/%Y", errors="coerce")
    dq.log("customers", "signup_date in dd/mm/yyyy format", iso.isna().sum(), "parsed to ISO date")
    c["signup_date"] = iso.fillna(dmy)
    dq.log("customers", "unparseable signup_date", c.signup_date.isna().sum(), "flagged")
    raw = c.city.astype(str).str.strip()
    fixed = raw.str.lower().map(CITY_FIX).fillna(raw.str.title())
    dq.log("customers", "non-standard city label (alias/case/space)", (fixed != c.city).sum(), "mapped to canonical city")
    c["city"] = fixed
    dq.log("customers", "city not in reference table", (~c.city.isin(cities.city)).sum(), "flagged")
    g = c.gender.astype(str).str.strip().str.lower().map(GENDER_FIX)
    dq.log("customers", "non-standard gender code", (g != c.gender).sum(), "mapped to Male/Female/Other")
    c["gender"] = g.fillna("Unknown")
    miss = c.age.isna()
    c["age_imputed"] = miss
    c["age"] = c.age.fillna(c.groupby("acquisition_channel").age.transform("median")).astype(int)
    dq.log("customers", "missing age", miss.sum(), "imputed with channel median (+flag)")
    c["loyalty_member"] = c.loyalty_member.astype(str).str.strip().str.lower().isin(["y", "yes", "1", "true"])
    c = c.merge(cities[["city", "state", "region", "tier"]], on="city", how="left")
    return c


def _products(dq):
    p = pd.read_csv(RAW / "products.csv", parse_dates=["launch_date"])
    canon = p.category.str.strip().str.lower().map(CAT_FIX)
    dq.log("products", "inconsistent category casing", (canon != p.category).sum(), "standardised")
    p["category"] = canon
    ratio = (p.unit_cost / p.list_price).groupby(p.category).transform("median")
    miss = p.unit_cost.isna()
    p["unit_cost"] = p.unit_cost.fillna((p.list_price * ratio).round(2))
    p["cost_imputed"] = miss
    dq.log("products", "missing unit_cost", miss.sum(), "imputed via category median cost ratio (+flag)")
    return p


def _orders(dq, cust_ids):
    o = pd.read_csv(RAW / "orders.csv")
    n = len(o); o = o.drop_duplicates()
    dq.log("orders", "exact duplicate rows", n - len(o), "dropped")
    n = len(o); o = o.drop_duplicates("order_id")
    dq.log("orders", "duplicate order_id", n - len(o), "kept first")
    o["order_ts"] = pd.to_datetime(o.order_ts, format="%Y-%m-%d %H:%M:%S")
    pm = o.payment_method.astype(str).str.strip()
    fixed = pm.str.lower().map(PAY_FIX).fillna(pm)
    dq.log("orders", "non-standard payment_method label", (fixed != o.payment_method).sum(), "standardised")
    o["payment_method"] = fixed
    orphan = ~o.customer_id.isin(cust_ids)
    dq.log("orders", "orphan customer_id (FK violation)", orphan.sum(), "dropped")
    o = o[~orphan].copy()
    o["is_late"] = (o.delivery_days > o.promised_days).astype(int)
    o["order_date"] = o.order_ts.dt.normalize()
    return o


def _items(dq, products, order_ids):
    it = pd.read_csv(RAW / "order_items.csv")
    n = len(it); it = it.drop_duplicates()
    dq.log("order_items", "exact duplicate rows", n - len(it), "dropped")
    n = len(it); it = it.drop_duplicates(["order_id", "line_no"])
    dq.log("order_items", "duplicate (order_id, line_no)", n - len(it), "kept first")
    neg = it.quantity <= 0
    dq.log("order_items", "non-positive quantity (sign error)", neg.sum(), "absolute value taken")
    it["quantity"] = it.quantity.abs()
    typo = it.unit_price > it.list_price * 1.05
    dq.log("order_items", "unit_price > list_price (100x typo)", typo.sum(), "recomputed from list_price & discount")
    it.loc[typo, "unit_price"] = (it.loc[typo, "list_price"] * (1 - it.loc[typo, "discount_pct"])).round(0)
    orphan = ~it.order_id.isin(order_ids) | ~it.product_id.isin(products.product_id)
    dq.log("order_items", "orphan order_id/product_id", orphan.sum(), "dropped")
    it = it[~orphan].merge(products[["product_id", "unit_cost"]], on="product_id", how="left")
    it["line_revenue"] = it.unit_price * it.quantity
    it["line_cost"] = it.unit_cost * it.quantity
    it["line_discount"] = (it.list_price - it.unit_price) * it.quantity
    return it.drop(columns="unit_cost")


def clean() -> pd.DataFrame:
    dq = DQ()
    cities = pd.read_csv(RAW / "cities.csv")
    cust = _customers(dq, cities)
    prod = _products(dq)
    orders = _orders(dq, set(cust.customer_id))
    items = _items(dq, prod, set(orders.order_id))
    mk = pd.read_csv(RAW / "marketing_spend.csv", parse_dates=["date"])
    promo = pd.read_csv(RAW / "promo_calendar.csv", parse_dates=["start_date", "end_date"])
    ab = pd.read_csv(RAW / "ab_test_sessions.csv", parse_dates=["session_start"])
    n = len(ab); ab = ab.drop_duplicates("session_id")
    dq.log("ab_test_sessions", "duplicate session_id", n - len(ab), "dropped")
    out = {"cities": cities, "customers": cust, "products": prod, "orders": orders, "order_items": items,
           "marketing_spend": mk, "promo_calendar": promo, "ab_test_sessions": ab}
    for k, df in out.items():
        df.to_parquet(PROCESSED / f"{k}.parquet", index=False)
    rep = pd.DataFrame(dq.rows)
    rep.to_csv(TABLES / "data_quality_report.csv", index=False)
    return rep


if __name__ == "__main__":
    print(clean().to_string())
