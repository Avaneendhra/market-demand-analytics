# Market Demand & Customer Intelligence

**End-to-end retail analytics: SQL · Python · Machine Learning · Forecasting · Experimentation · BI**

[![pipeline](https://github.com/Avaneendhra/market-demand-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Avaneendhra/market-demand-analytics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/SQL-DuckDB-FFF000?logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![statsmodels](https://img.shields.io/badge/stats-statsmodels-4B8BBE)
![Plotly](https://img.shields.io/badge/viz-Plotly-3F4F75?logo=plotly&logoColor=white)
![Power BI](https://img.shields.io/badge/BI-Power%20BI%20ready-F2C811?logo=powerbi&logoColor=black)
![License](https://img.shields.io/badge/license-MIT-green)

A complete analytics project for **UrbanKart**, a fictional Indian omnichannel retailer with 24 cities, 7 categories, 44k customers and 206k orders (Jan 2023 – Nov 2026). **One command** runs the whole thing. It cleans messy source extracts, builds a star-schema warehouse and runs 10 SQL analyses. Then it does demand forecasting, churn prediction, price-elasticity econometrics and an A/B-test readout. Finally it produces a dashboard, an executive summary and an Excel workbook.

**[▶ Open the live interactive dashboard](https://avaneendhra.github.io/market-demand-analytics/)** &nbsp;·&nbsp; [Executive summary](reports/executive_summary.md) &nbsp;·&nbsp; [Excel KPI workbook](reports/UrbanKart_KPI_Workbook.xlsx) &nbsp;·&nbsp; [SQL](sql/) &nbsp;·&nbsp; [Power BI guide](powerbi/README.md)

![UrbanKart dashboard: overview tab](docs/screenshots/overview.png)

---

## Business questions → answers

| Question | Approach | Answer (this run) |
|---|---|---|
| **How much will we sell next quarter, and how much stock do we need?** | Global gradient-boosting forecaster with promo/festival covariates, back-tested over 26 weeks against Holt-Winters and seasonal-naive | **55.1k units** over 13 weeks, peaking in the week of 21 Dec 2026. WAPE **11.9%** vs 17.3% for naive. Safety stock and reorder points for each category |
| **Where is demand growing?** | SQL window functions, `GROUPING SETS`, city opportunity score | Tier-2/3 cities grew from **35% to 48%** of revenue (2023 → 2026). Top opportunities: Delhi, Indore, Hyderabad |
| **Which customers will churn, and is saving them worth it?** | Churn model validated out-of-time, plus campaign economics | AUC **0.80**. **1,131** customers are worth an offer (expected net +₹1.7 lakh) |
| **Do discounts and sale events make money?** | Log-log elasticity regression (HC3 errors), event-uplift SQL | **No.** An extra 10% discount cuts gross profit in all 7 categories. The Big Festive Sale lifts GMV 57% but runs at **−18.9%** gross margin |
| **Which channels bring profitable customers?** | Cohort 12-month contribution LTV vs CAC | Referral earns **5.6x** LTV:CAC; Influencer only **2.2x** |
| **Should we ship the new checkout?** | A/B test: z-test, Newcombe CI, SRM, bootstrap, power, interaction and novelty checks | Ship on **mobile** (+18.0%, p < 0.001). Keep desktop on control (−1.7%, not significant). Keep a holdout |
| **What hurts retention operationally?** | First-order experience analysis (SQL `LEAD`) | A late first delivery cuts the 90-day repeat rate from **60.9% to 48.1%**. COD orders fail **2.2x** as often as prepaid ones |

## Key findings & recommendations

1. **The festive season decides the year.** Oct–Nov delivered 21% of 2025 revenue, so inventory, staffing and marketing should be planned around Sep–Nov.
2. **Discounting destroys profit.** Category elasticities (−0.1 to −1.1) are far below break-even levels (−2 to −14). Replace blanket sales with targeted, margin-floored offers.
3. **Fix last-mile delivery before scaling Tier-3.** The Tier-3 late-delivery rate is 22.7%, against 7.6% in Tier-1, and a late first order costs 12.8 pp of repeat rate.
4. **Move budget from Influencer to Referral.** Judge channels on LTV:CAC, not CAC alone.
5. **Protect the base.** Champions are 17% of buyers but 39% of revenue. Another 3,454 "Can't Lose Them" customers (22% of revenue) have gone quiet.
6. **Push prepaid over COD**, for example with UPI cashback. COD orders fail 20.0% of the time, prepaid orders 9.3%.

The full narrative with charts is in [`reports/executive_summary.md`](reports/executive_summary.md). It is generated automatically, so every number traces back to code.

## Architecture

```mermaid
flowchart LR
    A["8 raw CSV extracts<br/>~740k rows, deliberately messy"] --> B["clean.py<br/>20 data-quality rules + audit log"]
    B --> C[("DuckDB star schema<br/>2 facts · 4 dimensions")]
    C --> D["10 SQL analyses<br/>CTEs · window functions · ROLLUP"]
    C --> E["analysis.py<br/>RFM · cohorts · basket · elasticity<br/>A/B test · market scoring"]
    C --> F["ml.py<br/>demand forecasting · churn model"]
    D & E & F --> G["insights engine<br/>report.py"]
    G --> H["Interactive dashboard<br/>(GitHub Pages)"]
    G --> I["Executive summary"]
    G --> J["Excel KPI workbook"]
    C --> K["Power BI / Tableau CSVs"]
```

## What's inside

| Layer | Techniques |
|---|---|
| **Data engineering** | Realistic simulation of source systems. Cleaning covers duplicates, mixed date formats, city aliases, label standardisation, sign errors, 100x price typos and foreign-key checks, all recorded in an auditable [data-quality log](outputs/tables/data_quality_report.csv) |
| **SQL & modelling** | Kimball star schema in DuckDB ([DDL](sql/00_star_schema.sql)) · CTEs · `LAG`/`LEAD`/`NTILE`/`RANK`/running sums · `FILTER` · `GROUPING SETS`/`ROLLUP` · cohort retention · Pareto/ABC · LTV:CAC · event uplift |
| **Customer analytics** | RFM segmentation with an action playbook · cohort retention by channel · market-basket rules (support/confidence/lift) |
| **Machine learning** | Churn: 31 engineered features, out-of-time validation, Logistic Regression vs HistGradientBoosting, decile lift, permutation importance, campaign-ROI targeting |
| **Forecasting** | Direct multi-horizon global GBM (lags, YoY level, known promo calendar) · Holt-Winters and seasonal-naive baselines · WAPE/bias back-test · empirical P10–P90 intervals · safety stock and reorder points |
| **Statistics & econometrics** | Log-log price elasticity with traffic and seasonality controls (HC3) · two-proportion z-test, Newcombe CI, SRM χ², bootstrap revenue CI, MDE/power, logistic interaction and novelty tests |
| **BI & storytelling** | Self-contained Plotly dashboard (6 tabs, works offline) · auto-written executive summary · formatted Excel workbook with native charts · Power BI model and DAX |
| **Engineering** | One-command, deterministic pipeline (seeded; reruns are bit-identical) · 19 pytest checks · GitHub Actions CI |

## Model performance

**Demand forecast:** 26-week out-of-sample back-test, WAPE (lower is better)

| Category | Global GBM | Holt-Winters | Seasonal naive |
|---|---|---|---|
| **All categories** | **11.9%** | 12.8% | 17.3% |
| Electronics | **9.9%** | 15.0% | 24.3% |
| Home & Kitchen | **9.0%** | 13.4% | 16.3% |
| Sports & Fitness | **12.8%** | 15.3% | 21.7% |
| Fashion | **14.7%** | 15.7% | 20.4% |
| Appliances | **15.1%** | 19.9% | 20.3% |
| Grocery & Gourmet | 10.0% | **9.5%** | 13.1% |
| Beauty & Personal Care | 13.5% | **8.9%** | 12.4% |

The GBM wins overall and in 5 of 7 categories. Holt-Winters does better on the smoother Grocery and Beauty series, so choosing the model per category is an easy next gain.

![Demand forecast: back-test and 13-week forecast](outputs/figures/05_demand_forecast.png)

**Churn model:** trained on the 2026-06-03 snapshot and tested on 2026-09-01 (out-of-time). "Churned" means no purchase in the next 90 days; the base rate is 61%.

| Model | ROC-AUC | PR-AUC | Brier | Top-decile lift | Churners caught in top 30% |
|---|---|---|---|---|---|
| Logistic Regression | 0.794 | 0.857 | 0.180 | 1.56x | 43.6% |
| **Gradient Boosting** | **0.799** | **0.862** | **0.179** | **1.57x** | **43.9%** |

## Validated against known ground truth

The data is synthetic, and the generator plants business "truths" in it. That makes it possible to check whether each method recovers what is really there:

| Planted truth | What the analysis found | |
|---|---|---|
| Checkout redesign: +15% conversion on mobile, −3% on desktop | Mobile **+18.0%** (95% CI +11% to +25%), desktop −1.7% (n.s.), device interaction p < 0.001 | ✅ |
| The checkout effect is constant over time | Variant × week trend test gives **p = 0.02** | ⚠️ A genuine false positive (α = 5% means 1 in 20). This is why the recommendation keeps a post-launch holdout |
| Late delivery raises churn risk, especially on a first order | After a late first delivery, the 90-day repeat rate drops from 60.9% to 48.1% | ✅ |
| COD carries higher cancellation and return risk | COD orders fail 20.0% of the time vs 9.3% for prepaid | ✅ |
| 9 complementary sub-category pairs | The top 9 association rules by lift are exactly those 9 pairs | ✅ |
| Referral is the cheapest, best-retaining channel; Influencer the most expensive | Referral is best (5.6x LTV:CAC), Influencer worst (2.2x) | ✅ |
| Category price elasticities from −0.5 to −1.8 | Near-identical ranking (Spearman ρ = 0.93) but **attenuated** (−0.14 to −1.08). Discounts mostly overlap across categories, so the regression sees net share-shift effects | ⚠️ The profit conclusion holds either way |

![Price elasticity: estimate vs ground truth](outputs/figures/06_price_elasticity.png)

## Dashboard tour

<table>
<tr>
<td width="50%"><img src="docs/screenshots/demand.png" alt="Demand and forecast tab"><br><b>Demand & Forecast</b>: per-category forecast selector, model accuracy, seasonality, inventory plan</td>
<td width="50%"><img src="docs/screenshots/customers.png" alt="Customers tab"><br><b>Customers</b>: cohort retention, LTV:CAC, RFM playbook, churn model, at-risk list</td>
</tr>
<tr>
<td width="50%"><img src="docs/screenshots/pricing.png" alt="Pricing and promotions tab"><br><b>Pricing & Promotions</b>: event uplift vs margin, elasticities, cost of an extra 10% discount, basket rules</td>
<td width="50%"><img src="docs/screenshots/experiment.png" alt="Experiment tab"><br><b>Experiment</b>: conversion by device, weekly and cumulative lift, full statistical readout</td>
</tr>
<tr>
<td width="50%"><img src="docs/screenshots/markets.png" alt="Markets and operations tab"><br><b>Markets & Ops</b>: city growth vs scale, delivery and payment risk, opportunity ranking</td>
<td width="50%"><img src="outputs/figures/03_cohort_retention.png" alt="Cohort retention heatmap"><br><b>Static charts</b>: 11 publication-quality PNGs in <a href="outputs/figures">outputs/figures</a></td>
</tr>
</table>

## Data model

```mermaid
erDiagram
    dim_city ||--o{ dim_customer : "city"
    dim_customer ||--o{ fact_orders : "customer_id"
    dim_customer ||--o{ fact_sales : "customer_id"
    dim_product ||--o{ fact_sales : "product_id"
    dim_date ||--o{ fact_orders : "order_date"
    dim_date ||--o{ fact_sales : "order_date"
    fact_orders ||--|{ fact_sales : "order_id"
```

| Table | Grain | Rows |
|---|---|---|
| `fact_sales` | order line | 338,799 |
| `fact_orders` | order, with unit-economics columns | 206,542 |
| `dim_customer` | customer | 44,165 |
| `dim_product` | SKU | 362 |
| `dim_city` | city (tier, region, lat/lon) | 24 |
| `dim_date` | day, with sale-event flags | 1,551 |

## The dataset

No retailer publishes order-level data that combines costs, deliveries, marketing spend and experiments. So [`src/generate_data.py`](src/generate_data.py) simulates eight source-system extracts with realistic Indian e-commerce behaviour:

- **Demand:** weekly and annual seasonality; Diwali, Big Festive Sale, Independence Day and other events; summer AC and cooler peaks; winter wear; category price elasticities; ~25% annual growth, faster in Tier-2/3.
- **Customers:** each customer buys via a Poisson process with their own frequency. Churn depends on acquisition channel, loyalty membership, and late or cancelled orders.
- **Operations:** delivery times vary by tier and slow down in the festive season. COD drives cancellations (RTO); category drives returns.
- **Commercial:** marketing spend is tied to acquisitions (CAC). A 4-week checkout A/B test covers 140k sessions.
- **Dirt for the cleaning layer:** duplicate rows, `dd/mm/yyyy` mixed with ISO dates, "Bombay"/"Bangalore"/"BLR" aliases, `M`/`F` codes, `Y`/`Yes`/`1` flags, upper-cased categories, missing ages and costs, negative quantities and 100x price typos.

200-row samples of every raw table are in [`data/sample/`](data/sample/). The full dataset (~40 MB) is not committed because the pipeline regenerates it in seconds.

## Project structure

```
market-demand-analytics/
├── run_pipeline.py              # one command: data → warehouse → SQL → models → dashboard → reports
├── src/
│   ├── config.py                # paths, dates, constants
│   ├── generate_data.py         # synthetic source systems: planted truths + injected dirt
│   ├── clean.py                 # cleaning & data-quality audit log
│   ├── warehouse.py             # DuckDB star schema, BI exports, SQL runner
│   ├── analysis.py              # KPIs, RFM, cohorts, basket, elasticity, A/B test, city scoring
│   ├── ml.py                    # demand forecasting + churn model
│   ├── charts.py                # static matplotlib charts
│   ├── dashboard.py             # self-contained Plotly dashboard
│   └── report.py                # insights engine, executive summary, Excel workbook
├── sql/                         # star-schema DDL + 10 analytical queries
├── tests/                       # 19 pytest checks: data quality, warehouse integrity, model gates
├── scripts/capture_screenshots.py
├── powerbi/README.md            # relationships + DAX measures
├── data/sample/                 # 200-row samples of each raw extract
├── outputs/                     # figures/, tables/, sql_results/, run_summary.json
├── reports/                     # executive_summary.md, UrbanKart_KPI_Workbook.xlsx
└── docs/                        # GitHub Pages dashboard (index.html) + screenshots
```

## Run it yourself

Requires Python 3.12+ (tested on 3.14).

```bash
git clone https://github.com/Avaneendhra/market-demand-analytics.git
cd market-demand-analytics
python -m venv .venv
.venv\Scripts\activate                  # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python run_pipeline.py                  # ~30 s: data → warehouse → SQL → models → dashboard → reports
pytest                                  # 19 checks
python scripts/capture_screenshots.py   # optional: refresh screenshots (needs Edge or Chrome)
```

Then open `reports/dashboard.html`, or load `data/warehouse/powerbi_star_schema/*.csv` into Power BI ([guide](powerbi/README.md)). `python run_pipeline.py --skip-generate` reuses the existing raw data.

## Assumptions & limitations

- **The data is synthetic.** It mirrors real patterns but is not real company data. Swap in real extracts with the same schema to reuse the pipeline.
- **Unit-economics costs are assumptions:** ₹70 fulfilment, ₹150 reverse logistics, ₹90 COD RTO, and a 1.8% payment-gateway fee.
- **Churn-campaign ROI** assumes a ₹250 offer and a 15% save rate. Validate both with a randomised holdout before scaling.
- **Forecast intervals** are empirical (back-test residual quantiles), not model-based.

## Next steps

Per-category model selection with hierarchical forecast reconciliation · probabilistic CLV (BG/NBD + Gamma-Gamma) · uplift modelling for churn offers · dbt for the SQL layer, with orchestration in Prefect or Airflow · a published Power BI report.

## License

[MIT](LICENSE)
