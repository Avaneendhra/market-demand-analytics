-- 04 | Product ABC / Pareto classification on the last 12 months (Dec-2025 .. Nov-2026)
WITH pr AS (
    SELECT product_id, sum(net_revenue) AS net_revenue, sum(net_units) AS net_units
    FROM fact_sales
    WHERE order_date >= DATE '2025-12-01'
    GROUP BY 1
),
ranked AS (
    SELECT p.product_id, p.product_name, p.category, p.sub_category, pr.net_revenue, pr.net_units,
           row_number() OVER (ORDER BY pr.net_revenue DESC)                                     AS revenue_rank,
           sum(pr.net_revenue) OVER (ORDER BY pr.net_revenue DESC ROWS UNBOUNDED PRECEDING)
             / sum(pr.net_revenue) OVER ()                                                      AS cumulative_share
    FROM pr JOIN dim_product p USING (product_id)
)
SELECT *,
       CASE WHEN cumulative_share <= 0.80 THEN 'A' WHEN cumulative_share <= 0.95 THEN 'B' ELSE 'C' END AS abc_class,
       round(revenue_rank / count(*) OVER (), 4)                                                     AS sku_percentile
FROM ranked
ORDER BY revenue_rank;
