-- 08 | Does a late FIRST delivery kill repeat purchase? (LEAD window to find the next order)
WITH seq AS (
    SELECT o.*, LEAD(order_date) OVER (PARTITION BY customer_id ORDER BY order_ts) AS next_order_date
    FROM fact_orders o
),
first_orders AS (
    SELECT s.*, c.tier
    FROM seq s JOIN dim_customer c USING (customer_id)
    WHERE s.customer_order_seq = 1
      AND s.channel <> 'Store'
      AND s.order_status <> 'Cancelled'
      AND s.order_date <= DATE '2026-11-30' - INTERVAL 90 DAY        -- full 90-day observation window
)
SELECT coalesce('Tier ' || tier, 'All tiers')                         AS tier,
       CASE WHEN is_late = 1 THEN 'Late' ELSE 'On time' END            AS first_delivery,
       count(*)                                                        AS customers,
       round(avg(CASE WHEN date_diff('day', order_date, next_order_date) <= 90 THEN 1 ELSE 0 END), 4) AS repeat_rate_90d,
       round(avg(CASE WHEN next_order_date IS NOT NULL THEN 1 ELSE 0 END), 4)                         AS ever_repeat_rate
FROM first_orders
GROUP BY GROUPING SETS ((is_late), (tier, is_late))
ORDER BY tier NULLS FIRST, first_delivery;
