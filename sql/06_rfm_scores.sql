-- 06 | RFM base table with quintile scores (NTILE) as of 2026-12-01; segment names are applied in Python
WITH base AS (
    SELECT customer_id,
           date_diff('day', max(order_date), DATE '2026-12-01')  AS recency_days,
           count(*) FILTER (WHERE order_status <> 'Cancelled')    AS frequency,
           sum(net_revenue)                                       AS monetary
    FROM fact_orders
    GROUP BY 1
)
SELECT *,
       6 - NTILE(5) OVER (ORDER BY recency_days, customer_id)  AS r_score,   -- most recent  -> 5
       NTILE(5) OVER (ORDER BY frequency, customer_id)         AS f_score,
       NTILE(5) OVER (ORDER BY monetary, customer_id)          AS m_score
FROM base
ORDER BY customer_id;
