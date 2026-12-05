-- 07 | Payment-method risk: cancellations (RTO) & returns by payment type and city tier
SELECT o.payment_method, 'Tier ' || c.tier AS tier,
       count(*)                                                                  AS orders,
       round(avg(CASE WHEN o.order_status = 'Cancelled' THEN 1 ELSE 0 END), 4)  AS cancel_rate,
       round(avg(CASE WHEN o.order_status = 'Returned'  THEN 1 ELSE 0 END), 4)  AS return_rate,
       round(avg(CASE WHEN o.order_status <> 'Completed' THEN 1 ELSE 0 END), 4) AS failed_order_rate,
       sum(o.gmv) FILTER (WHERE o.order_status <> 'Completed')                   AS failed_gmv,
       round(avg(o.contribution_margin), 0)                                      AS avg_contribution_per_order
FROM fact_orders o
JOIN dim_customer c USING (customer_id)
WHERE o.channel <> 'Store'
GROUP BY ROLLUP (o.payment_method, c.tier)
ORDER BY o.payment_method NULLS LAST, tier NULLS FIRST;
