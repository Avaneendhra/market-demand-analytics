"""Integrity checks on the DuckDB star schema."""
from src.config import POWERBI
from src.warehouse import STAR


def test_revenue_reconciles_between_fact_tables(con):
    lines = con.execute("SELECT sum(net_revenue) FROM fact_sales").fetchone()[0]
    orders = con.execute("SELECT sum(net_revenue) FROM fact_orders").fetchone()[0]
    assert abs(lines - orders) <= 1e-6 * lines


def test_referential_integrity(con):
    orphans = con.execute("""
        SELECT (SELECT count(*) FROM fact_sales s LEFT JOIN dim_product p USING (product_id) WHERE p.product_id IS NULL)
             + (SELECT count(*) FROM fact_orders o LEFT JOIN dim_customer c USING (customer_id) WHERE c.customer_id IS NULL)
             + (SELECT count(*) FROM dim_customer c LEFT JOIN dim_city ci USING (city) WHERE ci.city IS NULL)
    """).fetchone()[0]
    assert orphans == 0


def test_exactly_one_first_order_per_buyer(con):
    buyers, firsts = con.execute("""
        SELECT count(DISTINCT customer_id), count(*) FILTER (WHERE customer_order_seq = 1) FROM fact_orders
    """).fetchone()
    assert buyers == firsts


def test_date_dimension_is_gapless(con):
    n, span = con.execute("SELECT count(*), date_diff('day', min(date_key), max(date_key)) + 1 FROM dim_date").fetchone()
    assert n == span


def test_star_schema_exported_for_bi_tools(con):
    for t in STAR:
        assert (POWERBI / f"{t}.csv").stat().st_size > 0
