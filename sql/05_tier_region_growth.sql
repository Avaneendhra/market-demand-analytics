-- 05 | Market growth by city tier & region, like-for-like Jan-Nov (where is demand growing?)
WITH t AS (
    SELECT c.tier, c.region, year(o.order_date) AS year,
           sum(o.net_revenue)               AS net_revenue,
           count(DISTINCT o.customer_id)    AS active_customers,
           count(*)                         AS orders,
           avg(o.is_late) FILTER (WHERE o.channel <> 'Store' AND o.order_status <> 'Cancelled') AS late_rate,
           avg(CASE WHEN o.payment_method = 'COD' THEN 1 ELSE 0 END) AS cod_share
    FROM fact_orders o
    JOIN dim_customer c USING (customer_id)
    WHERE month(o.order_date) <= 11
    GROUP BY GROUPING SETS ((c.tier, year(o.order_date)), (c.tier, c.region, year(o.order_date)))
)
SELECT 'Tier ' || tier AS tier, coalesce(region, 'All regions') AS region, year,
       net_revenue, active_customers, orders,
       round(net_revenue / active_customers, 0)                                                    AS revenue_per_customer,
       round(late_rate, 4) AS late_rate, round(cod_share, 4) AS cod_share,
       round(net_revenue / LAG(net_revenue) OVER (PARTITION BY tier, region ORDER BY year) - 1, 4) AS yoy_growth,
       round(net_revenue / sum(net_revenue) OVER (PARTITION BY year, region IS NULL), 4)           AS share_of_year
FROM t
ORDER BY region NULLS FIRST, tier, year;
