-- 03 | Monthly acquisition-cohort retention matrix (customer is "retained" in month N if they ordered)
WITH first_order AS (
    SELECT customer_id, min(date_trunc('month', order_date))::DATE AS cohort_month
    FROM fact_orders GROUP BY 1
),
activity AS (
    SELECT DISTINCT o.customer_id, f.cohort_month,
           date_diff('month', f.cohort_month, date_trunc('month', o.order_date)::DATE) AS month_number
    FROM fact_orders o JOIN first_order f USING (customer_id)
),
cohort_size AS (
    SELECT cohort_month, count(*) AS cohort_customers FROM first_order GROUP BY 1
)
SELECT a.cohort_month, s.cohort_customers, a.month_number,
       count(*)                                    AS active_customers,
       round(count(*) / s.cohort_customers, 4)     AS retention_rate
FROM activity a
JOIN cohort_size s USING (cohort_month)
GROUP BY a.cohort_month, s.cohort_customers, a.month_number
ORDER BY a.cohort_month, a.month_number;
