-- 02 | Category performance, like-for-like Jan-Nov each year (2026 data ends 30-Nov)
--      share of wallet, margin %, YoY growth and rank (window functions over partitions)
WITH cy AS (
    SELECT p.category, year(s.order_date) AS year,
           sum(s.net_revenue)  AS net_revenue,
           sum(s.net_units)    AS net_units,
           sum(s.gross_margin) AS gross_margin,
           sum(s.discount_amount) / NULLIF(sum(s.gmv + s.discount_amount), 0) AS avg_discount_rate
    FROM fact_sales s
    JOIN dim_product p USING (product_id)
    WHERE month(s.order_date) <= 11
    GROUP BY 1, 2
)
SELECT category, year, net_revenue, net_units,
       round(gross_margin / net_revenue, 4)                                              AS gross_margin_pct,
       round(avg_discount_rate, 4)                                                       AS avg_discount_rate,
       round(net_revenue / sum(net_revenue) OVER (PARTITION BY year), 4)                 AS revenue_share,
       round(net_revenue / LAG(net_revenue) OVER (PARTITION BY category ORDER BY year) - 1, 4) AS yoy_growth,
       RANK() OVER (PARTITION BY year ORDER BY net_revenue DESC)                         AS revenue_rank
FROM cy
ORDER BY year, revenue_rank;
