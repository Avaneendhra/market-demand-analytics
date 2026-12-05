# Power BI / Tableau guide

`python run_pipeline.py` exports the warehouse star schema as CSVs to
`data/warehouse/powerbi_star_schema/`:

| File | Grain | Rows (approx.) |
|---|---|---|
| `fact_sales.csv` | order line | 339k |
| `fact_orders.csv` | order | 207k |
| `dim_customer.csv` | customer | 44k |
| `dim_product.csv` | product (SKU) | 362 |
| `dim_city.csv` | city | 24 |
| `dim_date.csv` | day (2023-01-01 → 2027-03-31) | 1,551 |

## Model setup (Power BI Desktop)

1. **Get Data → Text/CSV**, load all six files. Set `order_date`, `date_key`, `signup_date` to *Date*.
2. **Mark `dim_date` as date table** (Table tools → Mark as date table → `date_key`).
3. Create relationships (all single-direction, many-to-one):

| From (many) | To (one) |
|---|---|
| `fact_sales[order_date]` | `dim_date[date_key]` |
| `fact_sales[product_id]` | `dim_product[product_id]` |
| `fact_sales[customer_id]` | `dim_customer[customer_id]` |
| `fact_orders[order_date]` | `dim_date[date_key]` |
| `fact_orders[customer_id]` | `dim_customer[customer_id]` |
| `dim_customer[city]` | `dim_city[city]` |

## DAX measures

```DAX
Net Revenue        = SUM ( fact_orders[net_revenue] )
GMV                = SUM ( fact_orders[gmv] )
Orders             = COUNTROWS ( fact_orders )
Completed Orders   = CALCULATE ( [Orders], fact_orders[order_status] = "Completed" )
AOV                = DIVIDE ( [Net Revenue], [Completed Orders] )
Gross Margin       = SUM ( fact_orders[gross_margin] )
Gross Margin %     = DIVIDE ( [Gross Margin], [Net Revenue] )
Contribution %     = DIVIDE ( SUM ( fact_orders[contribution_margin] ), [Net Revenue] )
Active Customers   = DISTINCTCOUNT ( fact_orders[customer_id] )
New Customers      = CALCULATE ( [Orders], fact_orders[customer_order_seq] = 1 )
Net Revenue LY     = CALCULATE ( [Net Revenue], SAMEPERIODLASTYEAR ( dim_date[date_key] ) )
YoY Growth %       = DIVIDE ( [Net Revenue] - [Net Revenue LY], [Net Revenue LY] )
Net Revenue YTD    = TOTALYTD ( [Net Revenue], dim_date[date_key] )
Late Delivery Rate = CALCULATE ( AVERAGE ( fact_orders[is_late] ),
                         fact_orders[channel] <> "Store", fact_orders[order_status] <> "Cancelled" )
Failed Order Rate  = DIVIDE ( CALCULATE ( [Orders], fact_orders[order_status] <> "Completed" ), [Orders] )

-- line-level measures (use with dim_product slicers)
Category Revenue   = SUM ( fact_sales[net_revenue] )
Units Sold         = SUM ( fact_sales[net_units] )
Discount Rate      = DIVIDE ( SUM ( fact_sales[discount_amount] ),
                         SUM ( fact_sales[gmv] ) + SUM ( fact_sales[discount_amount] ) )
Category Share     = DIVIDE ( [Category Revenue], CALCULATE ( [Category Revenue], ALL ( dim_product[category] ) ) )
```

## Suggested report pages

1. **Executive overview**: KPI cards (Net Revenue, YoY %, AOV, Gross Margin %, Late Delivery Rate), monthly trend, revenue by tier.
2. **Demand**: units by category × month matrix (conditional formatting = seasonality), sale-event calendar from `dim_date[is_sale_event]`.
3. **Customers**: signup cohort (`dim_customer[signup_cohort]`) × months-since matrix, acquisition-channel mix, loyalty split.
4. **Operations**: late-delivery rate by `dim_city[tier_label]`, failed-order rate by payment method, map visual on `dim_city[lat]/[lon]`.

Tableau: connect to the same CSVs and create the relationships above in the data model (logical layer).
