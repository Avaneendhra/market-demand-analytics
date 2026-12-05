-- 09 | Unit economics by acquisition channel: CAC vs 12-month customer value (LTV:CAC, payback)
--      Uses customers who signed up before 2025-12-01 so every customer has a full 12-month window.
WITH c AS (
    SELECT customer_id, acquisition_channel, signup_date
    FROM dim_customer
    WHERE signup_date < DATE '2025-12-01'
),
v AS (
    SELECT c.acquisition_channel, c.customer_id,
           coalesce(sum(o.net_revenue)         FILTER (WHERE o.order_date < c.signup_date + INTERVAL 365 DAY), 0) AS revenue_12m,
           coalesce(sum(o.contribution_margin) FILTER (WHERE o.order_date < c.signup_date + INTERVAL 365 DAY), 0) AS contribution_12m,
           coalesce(sum(o.contribution_margin) FILTER (WHERE o.order_date < c.signup_date + INTERVAL 90 DAY), 0)  AS contribution_90d
    FROM c LEFT JOIN fact_orders o USING (customer_id)
    GROUP BY 1, 2
),
spend AS (
    SELECT channel AS acquisition_channel, sum(spend_inr) AS spend
    FROM stg_marketing_spend
    WHERE date < DATE '2025-12-01'
    GROUP BY 1
)
SELECT v.acquisition_channel,
       count(*)                                              AS customers_acquired,
       round(avg(revenue_12m), 0)                            AS revenue_12m_per_customer,
       round(avg(contribution_12m), 0)                       AS ltv_12m_contribution,
       s.spend                                               AS acquisition_spend,
       round(s.spend / count(*), 0)                          AS cac,
       round(avg(contribution_12m) / (s.spend / count(*)), 2) AS ltv_to_cac,
       round(avg(contribution_90d) / (s.spend / count(*)), 2) AS payback_ratio_90d
FROM v LEFT JOIN spend s USING (acquisition_channel)
GROUP BY v.acquisition_channel, s.spend
ORDER BY ltv_to_cac DESC NULLS LAST;
