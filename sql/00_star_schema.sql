-- =====================================================================
-- 00_star_schema.sql  |  Kimball-style star schema built from staging
-- Facts : fact_orders (order grain), fact_sales (order-line grain)
-- Dims  : dim_date, dim_customer, dim_product, dim_city
-- KPI definitions
--   GMV            = value of all placed orders (incl. cancelled/returned)
--   Net revenue    = value of COMPLETED orders only
--   Gross margin   = net revenue - COGS
--   Contribution   = gross margin - fulfilment, reverse-logistics, RTO & payment-gateway costs
-- =====================================================================

CREATE OR REPLACE TABLE dim_date AS
SELECT d::DATE                               AS date_key,
       year(d)                               AS year,
       quarter(d)                            AS quarter,
       month(d)                              AS month,
       strftime(d, '%b')                     AS month_name,
       strftime(d, '%Y-%m')                  AS year_month,
       weekofyear(d)                         AS iso_week,
       date_trunc('week', d)::DATE           AS week_start,
       strftime(d, '%a')                     AS day_name,
       dayofweek(d) IN (0, 6)                AS is_weekend,
       EXISTS (SELECT 1 FROM stg_promo_calendar p
               WHERE d::DATE BETWEEN p.start_date AND p.end_date
                 AND p.event <> 'Flash Deal')  AS is_sale_event
FROM range(DATE '2023-01-01', DATE '2027-04-01', INTERVAL 1 DAY) AS t(d);

CREATE OR REPLACE TABLE dim_city AS
SELECT city, state, region, tier, 'Tier ' || tier AS tier_label, has_store, lat, lon
FROM stg_cities;

CREATE OR REPLACE TABLE dim_product AS
SELECT product_id, product_name, category, sub_category, brand, list_price, unit_cost,
       round(1 - unit_cost / list_price, 4) AS list_margin_pct, launch_date, cost_imputed
FROM stg_products;

CREATE OR REPLACE TABLE fact_sales AS
SELECT i.order_id, i.line_no, o.customer_id, i.product_id, o.order_date, o.channel, o.order_status,
       i.quantity, i.list_price, i.unit_price, i.discount_pct,
       i.line_revenue                                                     AS gmv,
       i.line_discount                                                    AS discount_amount,
       CASE WHEN o.order_status = 'Completed' THEN i.quantity     ELSE 0 END AS net_units,
       CASE WHEN o.order_status = 'Completed' THEN i.line_revenue ELSE 0 END AS net_revenue,
       CASE WHEN o.order_status = 'Completed' THEN i.line_cost    ELSE 0 END AS cogs,
       CASE WHEN o.order_status = 'Completed' THEN i.line_revenue - i.line_cost ELSE 0 END AS gross_margin
FROM stg_order_items i
JOIN stg_orders o USING (order_id);

CREATE OR REPLACE TABLE fact_orders AS
WITH lines AS (
    SELECT order_id, count(*) AS line_items, sum(quantity) AS units, sum(gmv) AS gmv,
           sum(discount_amount) AS discount_amount, sum(net_revenue) AS net_revenue,
           sum(cogs) AS cogs, sum(gross_margin) AS gross_margin,
           count(DISTINCT p.category) AS n_categories
    FROM fact_sales s JOIN dim_product p USING (product_id)
    GROUP BY order_id
)
SELECT o.order_id, o.customer_id, o.order_ts, o.order_date, o.channel, o.payment_method, o.order_status,
       o.promised_days, o.delivery_days, o.is_late, o.shipping_fee,
       l.line_items, l.units, l.n_categories, l.gmv, l.discount_amount, l.net_revenue, l.cogs, l.gross_margin,
       -- unit-economics cost assumptions (documented in README)
       (CASE WHEN o.channel <> 'Store' AND o.order_status <> 'Cancelled' THEN 70 ELSE 0 END
        + CASE WHEN o.order_status = 'Returned' THEN 150 ELSE 0 END
        + CASE WHEN o.order_status = 'Cancelled' AND o.payment_method = 'COD' THEN 90 ELSE 0 END
        + CASE WHEN o.payment_method NOT IN ('COD', 'Cash') AND o.order_status = 'Completed'
               THEN 0.018 * l.net_revenue ELSE 0 END)                                    AS variable_cost,
       l.gross_margin + o.shipping_fee - (CASE WHEN o.channel <> 'Store' AND o.order_status <> 'Cancelled' THEN 70 ELSE 0 END
        + CASE WHEN o.order_status = 'Returned' THEN 150 ELSE 0 END
        + CASE WHEN o.order_status = 'Cancelled' AND o.payment_method = 'COD' THEN 90 ELSE 0 END
        + CASE WHEN o.payment_method NOT IN ('COD', 'Cash') AND o.order_status = 'Completed'
               THEN 0.018 * l.net_revenue ELSE 0 END)                                    AS contribution_margin,
       row_number() OVER (PARTITION BY o.customer_id ORDER BY o.order_ts)                AS customer_order_seq
FROM stg_orders o
JOIN lines l USING (order_id);

CREATE OR REPLACE TABLE dim_customer AS
WITH agg AS (
    SELECT customer_id, min(order_date) AS first_order_date, max(order_date) AS last_order_date,
           count(*) AS lifetime_orders, sum(net_revenue) AS lifetime_net_revenue
    FROM fact_orders GROUP BY customer_id
)
SELECT c.customer_id, c.signup_date, date_trunc('month', c.signup_date)::DATE AS signup_cohort,
       c.city, c.state, c.region, c.tier, c.gender, c.age, c.age_imputed,
       CASE WHEN c.age < 25 THEN '18-24' WHEN c.age < 35 THEN '25-34'
            WHEN c.age < 45 THEN '35-44' ELSE '45+' END                               AS age_band,
       c.acquisition_channel, c.loyalty_member,
       a.first_order_date, a.last_order_date,
       coalesce(a.lifetime_orders, 0)        AS lifetime_orders,
       coalesce(a.lifetime_net_revenue, 0)   AS lifetime_net_revenue,
       a.first_order_date IS NOT NULL         AS is_buyer
FROM stg_customers c
LEFT JOIN agg a USING (customer_id);
