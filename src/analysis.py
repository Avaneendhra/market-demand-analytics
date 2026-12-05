"""Python analytics layer on top of the DuckDB warehouse.

customer segmentation (RFM), cohort retention, market-basket rules, econometric price elasticity,
A/B-test readout, city market-opportunity scoring and headline KPIs.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep

from .config import TABLES, TRUE_ELASTICITY, SEED

warnings.filterwarnings("ignore", category=FutureWarning)
CUTOFF = pd.Timestamp("2026-12-01")


def _save(df, name):
    df.to_csv(TABLES / f"{name}.csv", index=False)
    return df


# --------------------------------------------------------------------------- headline KPIs
def headline_kpis(con) -> dict:
    q = """
    SELECT
      sum(net_revenue) FILTER (WHERE order_date >= DATE '2025-12-01')                                   AS ltm_net_revenue,
      sum(net_revenue) FILTER (WHERE order_date >= DATE '2026-01-01')                                   AS ytd_2026,
      sum(net_revenue) FILTER (WHERE order_date BETWEEN DATE '2025-01-01' AND DATE '2025-11-30')        AS ytd_2025,
      count(*) FILTER (WHERE order_date >= DATE '2025-12-01')                                           AS ltm_orders,
      count(DISTINCT customer_id) FILTER (WHERE order_date >= DATE '2025-12-01')                        AS ltm_customers,
      sum(net_revenue) FILTER (WHERE order_date >= DATE '2025-12-01')
        / count(*) FILTER (WHERE order_date >= DATE '2025-12-01' AND order_status = 'Completed')        AS ltm_aov,
      sum(gross_margin) FILTER (WHERE order_date >= DATE '2025-12-01')
        / sum(net_revenue) FILTER (WHERE order_date >= DATE '2025-12-01')                               AS ltm_gm_pct,
      sum(contribution_margin) FILTER (WHERE order_date >= DATE '2025-12-01')
        / sum(net_revenue) FILTER (WHERE order_date >= DATE '2025-12-01')                               AS ltm_cm_pct,
      avg(is_late) FILTER (WHERE order_date >= DATE '2025-12-01' AND channel <> 'Store'
                            AND order_status <> 'Cancelled')                                            AS ltm_late_rate,
      avg(CASE WHEN order_status <> 'Completed' THEN 1 ELSE 0 END) FILTER (WHERE order_date >= DATE '2025-12-01') AS ltm_fail_rate
    FROM fact_orders"""
    k = con.execute(q).df().iloc[0].to_dict()
    k["ytd_yoy_growth"] = k["ytd_2026"] / k["ytd_2025"] - 1
    rep = con.execute("""SELECT avg(CASE WHEN lifetime_orders >= 2 THEN 1 ELSE 0 END) FROM dim_customer
                         WHERE is_buyer AND first_order_date < DATE '2026-06-01'""").fetchone()[0]
    k["repeat_customer_rate"] = rep
    return {key: float(v) for key, v in k.items()}


# --------------------------------------------------------------------------- RFM
SEGMENT_ACTION = {
    "Champions": "Reward & early access; ask for referrals (best LTV:CAC channel)",
    "Loyal Customers": "Upsell premium SKUs, loyalty-tier upgrade",
    "Potential Loyalists": "Onboarding journeys, cross-sell complementary categories",
    "New Customers": "Second-order nudge within 30 days; guarantee on-time delivery",
    "Need Attention": "Personalised recommendations, limited-time offers",
    "At Risk": "Win-back campaign with targeted (not blanket) discount",
    "Can't Lose Them": "Priority outreach / service call, high-value win-back offer",
    "Hibernating": "Low-cost reactivation (email/push) only",
    "Lost": "Suppress from paid retargeting to save spend",
}


def rfm_segments(rfm: pd.DataFrame):
    df = rfm.copy()
    df["r_score"] = pd.qcut(df.recency_days.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    df["f_score"] = pd.cut(df.frequency, [-1, 1, 2, 4, 8, np.inf], labels=[1, 2, 3, 4, 5]).astype(int)
    df["m_score"] = pd.qcut(df.monetary.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    r, f, m = df.r_score, df.f_score, df.m_score
    df["segment"] = np.select(
        [(r >= 4) & (f >= 4), (r >= 3) & (f >= 3), (r >= 4) & (f == 1), (r >= 3) & (f <= 2),
         (r <= 2) & (f >= 4) & (m >= 4), (r <= 2) & (f >= 3), (r == 2) & (f <= 2), r == 1],
        ["Champions", "Loyal Customers", "New Customers", "Potential Loyalists",
         "Can't Lose Them", "At Risk", "Hibernating", "Lost"], default="Need Attention")
    seg = (df.groupby("segment")
             .agg(customers=("customer_id", "size"), avg_recency_days=("recency_days", "mean"),
                  avg_frequency=("frequency", "mean"), avg_monetary=("monetary", "mean"),
                  total_revenue=("monetary", "sum"))
             .reset_index())
    seg["customer_share"] = seg.customers / seg.customers.sum()
    seg["revenue_share"] = seg.total_revenue / seg.total_revenue.sum()
    seg["recommended_action"] = seg.segment.map(SEGMENT_ACTION)
    seg = seg.sort_values("total_revenue", ascending=False).round(3)
    _save(df, "rfm_customers")
    return df, _save(seg, "rfm_segment_summary")


# --------------------------------------------------------------------------- cohorts
def cohort_views(cohort_long: pd.DataFrame, con):
    mat = cohort_long[cohort_long.month_number <= 12].pivot(index="cohort_month", columns="month_number",
                                                            values="retention_rate")
    mat.index = pd.to_datetime(mat.index).strftime("%Y-%m")
    mat.reset_index().to_csv(TABLES / "cohort_retention_matrix.csv", index=False)
    by_ch = con.execute("""
        WITH f AS (SELECT customer_id, min(order_date) AS first_dt FROM fact_orders GROUP BY 1),
        b AS (SELECT c.acquisition_channel, f.customer_id, f.first_dt FROM f JOIN dim_customer c USING (customer_id)
              WHERE f.first_dt < DATE '2025-11-01')
        SELECT b.acquisition_channel, k.m AS month_number,
               avg(CASE WHEN EXISTS (SELECT 1 FROM fact_orders o WHERE o.customer_id = b.customer_id
                     AND date_diff('month', date_trunc('month', b.first_dt), date_trunc('month', o.order_date)) = k.m)
                   THEN 1 ELSE 0 END) AS retention_rate
        FROM b CROSS JOIN (SELECT unnest([1, 3, 6, 12]) AS m) k
        GROUP BY ALL ORDER BY 1, 2""").df()
    return mat, _save(by_ch, "retention_by_acquisition_channel")


# --------------------------------------------------------------------------- market basket
def market_basket(con, min_pair_orders: int = 40):
    lines = con.execute("""SELECT DISTINCT s.order_id, p.sub_category FROM fact_sales s
                           JOIN dim_product p USING (product_id)""").df()
    n_orders = lines.order_id.nunique()
    multi = lines[lines.groupby("order_id").sub_category.transform("size") >= 2]
    pairs = multi.merge(multi, on="order_id")
    pairs = pairs[pairs.sub_category_x < pairs.sub_category_y]
    pc = pairs.groupby(["sub_category_x", "sub_category_y"]).size().rename("pair_orders").reset_index()
    single = lines.groupby("sub_category").size()
    rows = []
    for a, b, n_ab in pc.itertuples(index=False):
        for ant, con_ in ((a, b), (b, a)):
            conf = n_ab / single[ant]
            rows.append((ant, con_, n_ab, n_ab / n_orders, conf, conf / (single[con_] / n_orders)))
    rules = pd.DataFrame(rows, columns=["antecedent", "consequent", "pair_orders", "support", "confidence", "lift"])
    rules = rules[rules.pair_orders >= min_pair_orders].sort_values(["lift", "confidence"], ascending=False)
    return _save(rules.round(4).reset_index(drop=True), "market_basket_rules")


# --------------------------------------------------------------------------- price elasticity
def price_elasticity(con):
    wk = con.execute("""
        WITH w AS (
            SELECT date_trunc('week', s.order_date)::DATE AS week, p.category,
                   sum(s.quantity) AS units,
                   sum(s.unit_price * s.quantity) / sum(s.list_price * s.quantity) AS price_index
            FROM fact_sales s JOIN dim_product p USING (product_id)
            WHERE s.order_date >= DATE '2023-03-06' AND s.order_date < DATE '2026-11-30'
            GROUP BY 1, 2),
        t AS (SELECT date_trunc('week', order_date)::DATE AS week, count(*) AS total_orders
              FROM fact_orders GROUP BY 1)
        SELECT w.*, t.total_orders FROM w JOIN t USING (week) ORDER BY week""").df()
    wk["month"] = pd.to_datetime(wk.week).dt.month
    wk["trend"] = (pd.to_datetime(wk.week) - pd.to_datetime(wk.week).min()).dt.days / 365.25
    rows = []
    for cat, g in wk.groupby("category"):
        # log-log demand model; total_orders controls for site traffic, month FE for category seasonality
        m = smf.ols("np.log(units) ~ np.log(price_index) + np.log(total_orders) + C(month) + trend",
                    data=g).fit(cov_type="HC3")
        b, (lo, hi) = m.params["np.log(price_index)"], m.conf_int().loc["np.log(price_index)"]
        rows.append({"category": cat, "estimated_elasticity": b, "ci_low": lo, "ci_high": hi,
                     "p_value": m.pvalues["np.log(price_index)"], "r_squared": m.rsquared,
                     "true_elasticity_simulated": TRUE_ELASTICITY[cat], "weeks": len(g)})
    el = pd.DataFrame(rows)
    margins = con.execute("""SELECT p.category, sum(s.gross_margin)/sum(s.net_revenue) AS gm,
                                    sum(s.list_price*s.quantity - s.quantity*(s.list_price*(1-p.list_margin_pct)))
                                      / sum(s.list_price*s.quantity) AS list_margin
                             FROM fact_sales s JOIN dim_product p USING (product_id)
                             WHERE s.order_status='Completed' GROUP BY 1""").df()
    el = el.merge(margins, on="category")
    e = el.estimated_elasticity
    el["units_uplift_10pct_off"] = 0.9 ** e - 1
    # gross-profit change of an extra 10% discount vs list price: (m-0.10)/m * 0.9^e - 1
    el["gross_profit_change_10pct_off"] = (el.list_margin - 0.10) / el.list_margin * 0.9 ** e - 1
    el["breakeven_elasticity_10pct_off"] = -np.log(el.list_margin / (el.list_margin - 0.10)) / np.log(0.9)
    return _save(el.round(4), "price_elasticity"), wk


# --------------------------------------------------------------------------- A/B test
def ab_test(con, n_boot: int = 400):
    ab = con.execute("SELECT * FROM stg_ab_test_sessions ORDER BY session_id").df()
    rng = np.random.default_rng(SEED)
    out = {}
    n = ab.variant.value_counts().reindex(["control", "treatment"])
    out["srm_p_value"] = stats.chisquare(n.values).pvalue
    out["sessions"] = n.to_dict()

    def readout(df, label):
        g = df.groupby("variant").agg(sessions=("session_id", "size"), conversions=("purchased", "sum"),
                                      revenue=("revenue_inr", "sum")).reindex(["control", "treatment"])
        c, t = g.loc["control"], g.loc["treatment"]
        cr_c, cr_t = c.conversions / c.sessions, t.conversions / t.sessions
        z, p = proportions_ztest([t.conversions, c.conversions], [t.sessions, c.sessions])
        lo, hi = confint_proportions_2indep(t.conversions, t.sessions, c.conversions, c.sessions, method="newcomb")
        rc = df.loc[df.variant == "control", "revenue_inr"].to_numpy()
        rt = df.loc[df.variant == "treatment", "revenue_inr"].to_numpy()
        boots = [rng.choice(rt, rt.size).mean() - rng.choice(rc, rc.size).mean() for _ in range(n_boot)]
        pooled = (c.conversions + t.conversions) / (c.sessions + t.sessions)
        mde = (stats.norm.ppf(.975) + stats.norm.ppf(.8)) * np.sqrt(2 * pooled * (1 - pooled) / c.sessions)
        return {"segment": label, "control_sessions": int(c.sessions), "treatment_sessions": int(t.sessions),
                "control_cr": cr_c, "treatment_cr": cr_t, "abs_lift_pp": (cr_t - cr_c) * 100,
                "rel_lift": cr_t / cr_c - 1, "ci_low_pp": lo * 100, "ci_high_pp": hi * 100, "p_value": p,
                "rps_control": rc.mean(), "rps_treatment": rt.mean(), "rps_diff": rt.mean() - rc.mean(),
                "rps_diff_ci_low": np.percentile(boots, 2.5), "rps_diff_ci_high": np.percentile(boots, 97.5),
                "mde_abs_pp_80power": mde * 100, "significant": p < 0.05}

    res = [readout(ab, "All sessions")] + [readout(g, f"device={d}") for d, g in ab.groupby("device")]
    res += [readout(g, f"visitor={v}") for v, g in ab.groupby("visitor_type")]
    res = pd.DataFrame(res)
    logit = smf.logit("purchased ~ C(variant) * C(device)", data=ab).fit(disp=0)
    out["interaction_p_value"] = float(logit.pvalues.filter(like=":").iloc[0])
    aov = ab[ab.purchased == 1]
    out["aov_guardrail_p_value"] = float(stats.ttest_ind(aov[aov.variant == "treatment"].revenue_inr,
                                                         aov[aov.variant == "control"].revenue_inr,
                                                         equal_var=False).pvalue)
    # novelty check: does the treatment effect change week over week?
    ab["week_idx"] = ((ab.session_start - ab.session_start.min()).dt.days // 7).astype(int)
    nov = smf.logit("purchased ~ C(variant) * week_idx", data=ab).fit(disp=0)
    out["novelty_trend_p_value"] = float(nov.pvalues.filter(like=":").iloc[0])
    wk = ab.groupby(["week_idx", "variant"]).purchased.mean().unstack()
    out["weekly_rel_lift"] = (wk["treatment"] / wk["control"] - 1).round(4).tolist()
    ab["day"] = ab.session_start.dt.normalize()
    daily = ab.groupby(["day", "variant"]).agg(s=("session_id", "size"), c=("purchased", "sum")).unstack()
    cum = daily.cumsum()
    lift = (cum[("c", "treatment")] / cum[("s", "treatment")]) / (cum[("c", "control")] / cum[("s", "control")]) - 1
    daily_lift = lift.rename("cumulative_rel_lift").reset_index()
    _save(daily_lift, "ab_test_cumulative_lift")
    return _save(res.round(5), "ab_test_results"), out, daily_lift


# --------------------------------------------------------------------------- market opportunity
def city_opportunity(con):
    c = con.execute("""
        SELECT cu.city, ci.state, ci.region, ci.tier, ci.has_store, ci.lat, ci.lon,
               sum(o.net_revenue) FILTER (WHERE o.order_date >= DATE '2025-12-01')                         AS ltm_revenue,
               sum(o.net_revenue) FILTER (WHERE o.order_date >= DATE '2024-12-01' AND o.order_date < DATE '2025-12-01') AS prior_revenue,
               count(DISTINCT o.customer_id) FILTER (WHERE o.order_date >= DATE '2025-12-01')               AS ltm_customers,
               avg(o.is_late) FILTER (WHERE o.order_date >= DATE '2025-12-01' AND o.channel <> 'Store'
                                       AND o.order_status <> 'Cancelled')                                  AS late_rate,
               avg(CASE WHEN o.payment_method = 'COD' THEN 1 ELSE 0 END) FILTER (WHERE o.order_date >= DATE '2025-12-01') AS cod_share,
               sum(o.contribution_margin) FILTER (WHERE o.order_date >= DATE '2025-12-01')
                 / sum(o.net_revenue) FILTER (WHERE o.order_date >= DATE '2025-12-01')                     AS cm_pct
        FROM fact_orders o JOIN dim_customer cu USING (customer_id) JOIN dim_city ci ON ci.city = cu.city
        GROUP BY ALL""").df()
    c["yoy_growth"] = c.ltm_revenue / c.prior_revenue - 1
    c["revenue_per_customer"] = c.ltm_revenue / c.ltm_customers
    z = lambda s: ((s - s.mean()) / s.std()).clip(-2, 2)          # winsorised so one outlier can't dominate
    c["opportunity_score"] = (0.45 * z(c.yoy_growth) + 0.30 * z(np.log(c.ltm_revenue))
                              + 0.25 * z(c.revenue_per_customer)).round(3)
    hi_growth = c.yoy_growth >= c.yoy_growth.median()
    c["recommendation"] = np.select(
        [hi_growth & (c.late_rate > 0.15), hi_growth, c.late_rate > 0.15],
        ["Invest + fix last-mile first", "Invest: scale marketing & assortment", "Fix delivery SLA"],
        default="Maintain / optimise")
    return _save(c.sort_values("opportunity_score", ascending=False).round(4), "city_opportunity")
