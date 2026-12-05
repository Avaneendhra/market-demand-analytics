-- 10 | Sale-event effectiveness: daily GMV & margin during each event vs the 28 days before it
WITH events AS (
    SELECT DISTINCT event, start_date, end_date
    FROM stg_promo_calendar
    WHERE event <> 'Flash Deal' AND end_date <= DATE '2026-11-30'
),
daily AS (
    SELECT d.date_key, d.is_sale_event,
           coalesce(sum(o.gmv), 0) AS gmv, coalesce(sum(o.net_revenue), 0) AS net_revenue,
           coalesce(sum(o.gross_margin), 0) AS gross_margin, coalesce(sum(o.discount_amount), 0) AS discount
    FROM dim_date d LEFT JOIN fact_orders o ON o.order_date = d.date_key
    WHERE d.date_key <= DATE '2026-11-30'
    GROUP BY 1, 2
),
scored AS (
    SELECT e.event, year(e.start_date) AS year, e.start_date, e.end_date,
           avg(dl.gmv)          FILTER (WHERE dl.date_key BETWEEN e.start_date AND e.end_date) AS event_daily_gmv,
           avg(dl.gmv)          FILTER (WHERE dl.date_key BETWEEN e.start_date - INTERVAL 28 DAY AND e.start_date - INTERVAL 1 DAY
                                          AND NOT dl.is_sale_event)                          AS baseline_daily_gmv,
           sum(dl.gross_margin) FILTER (WHERE dl.date_key BETWEEN e.start_date AND e.end_date)
             / NULLIF(sum(dl.net_revenue) FILTER (WHERE dl.date_key BETWEEN e.start_date AND e.end_date), 0) AS event_margin_pct,
           sum(dl.gross_margin) FILTER (WHERE dl.date_key BETWEEN e.start_date - INTERVAL 28 DAY AND e.start_date - INTERVAL 1 DAY
                                          AND NOT dl.is_sale_event)
             / NULLIF(sum(dl.net_revenue) FILTER (WHERE dl.date_key BETWEEN e.start_date - INTERVAL 28 DAY
                                          AND e.start_date - INTERVAL 1 DAY AND NOT dl.is_sale_event), 0) AS baseline_margin_pct,
           sum(dl.discount) FILTER (WHERE dl.date_key BETWEEN e.start_date AND e.end_date)    AS discount_given
    FROM events e CROSS JOIN daily dl
    GROUP BY ALL
)
SELECT *, round(event_daily_gmv / baseline_daily_gmv - 1, 4) AS gmv_uplift
FROM scored
WHERE baseline_daily_gmv IS NOT NULL
ORDER BY start_date;
