-- 01 | Monthly KPI trend with MoM, YoY and YTD (window functions: LAG, running SUM)
WITH m AS (
    SELECT date_trunc('month', order_date)::DATE                              AS month,
           count(*)                                                           AS orders_placed,
           count(*) FILTER (WHERE order_status = 'Completed')                 AS orders_completed,
           sum(gmv)                                                           AS gmv,
           sum(net_revenue)                                                   AS net_revenue,
           sum(gross_margin)                                                  AS gross_margin,
           sum(contribution_margin)                                           AS contribution_margin,
           count(DISTINCT customer_id)                                        AS active_customers,
           count(*) FILTER (WHERE customer_order_seq = 1)                     AS new_customers
    FROM fact_orders
    GROUP BY 1
)
SELECT month, orders_placed, orders_completed, gmv, net_revenue, gross_margin, contribution_margin,
       active_customers, new_customers,
       round(net_revenue / orders_completed, 0)                               AS aov,
       round(gross_margin / net_revenue, 4)                                   AS gross_margin_pct,
       round(1 - orders_completed / orders_placed, 4)                         AS cancel_return_rate,
       round(net_revenue / LAG(net_revenue) OVER (ORDER BY month) - 1, 4)     AS mom_growth,
       round(net_revenue / LAG(net_revenue, 12) OVER (ORDER BY month) - 1, 4) AS yoy_growth,
       sum(net_revenue) OVER (PARTITION BY year(month) ORDER BY month)        AS ytd_net_revenue
FROM m
ORDER BY month;
