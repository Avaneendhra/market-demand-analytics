"""Data-quality contract for the cleaned (processed) layer."""
from src.config import CATEGORIES

PAYMENTS = {"UPI", "Credit Card", "Debit Card", "COD", "Net Banking", "Wallet", "Cash"}


def test_customers_are_unique_and_standardised(processed):
    c, cities = processed["customers"], processed["cities"]
    assert c.customer_id.is_unique
    assert c.signup_date.notna().all()
    assert set(c.city) <= set(cities.city), "every city must map to the reference table"
    assert set(c.gender) <= {"Male", "Female", "Other", "Unknown"}
    assert c.age.between(18, 65).all()
    assert c.loyalty_member.dtype == bool


def test_products_have_canonical_categories_and_costs(processed):
    p = processed["products"]
    assert p.product_id.is_unique
    assert set(p.category) == set(CATEGORIES)
    assert p.unit_cost.notna().all()
    assert (p.unit_cost < p.list_price).all()


def test_orders_are_valid(processed):
    o = processed["orders"]
    assert o.order_id.is_unique
    assert set(o.payment_method) <= PAYMENTS
    assert set(o.order_status) == {"Completed", "Cancelled", "Returned"}
    assert o.customer_id.isin(processed["customers"].customer_id).all()


def test_order_items_are_valid(processed):
    it = processed["order_items"]
    assert not it.duplicated(["order_id", "line_no"]).any()
    assert (it.quantity > 0).all(), "sign errors must be fixed"
    assert (it.unit_price <= it.list_price * 1.0001).all(), "100x price typos must be fixed"
    assert it.order_id.isin(processed["orders"].order_id).all()
