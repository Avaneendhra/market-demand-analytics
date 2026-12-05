"""Machine-learning layer: customer churn prediction and weekly category demand forecasting.

Churn  : out-of-time validation (train cutoff 2026-06-03, test cutoff 2026-09-01), Logistic Regression
         vs HistGradientBoosting, decile lift, permutation importance, revenue-at-risk targeting.
Demand : direct multi-horizon *global* gradient-boosting model with known-in-advance promo/festival
         covariates, back-tested on the last 26 weeks against seasonal-naive and Holt-Winters,
         then a 13-week forecast with empirical intervals and an inventory (safety-stock) plan.
"""
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .config import CATEGORIES, CHURN_WINDOW_DAYS, FORECAST_WEEKS, MODELS, SEED, TABLES

warnings.filterwarnings("ignore")
TRAIN_CUTOFF, TEST_CUTOFF, SCORE_CUTOFF = map(pd.Timestamp, ["2026-06-03", "2026-09-01", "2026-12-01"])


# =========================================================================== churn
def _orders(con):
    return con.execute("""
        SELECT o.customer_id, o.order_date, o.channel, o.payment_method, o.order_status, o.is_late,
               o.net_revenue, o.gmv, o.discount_amount, o.n_categories, o.contribution_margin,
               c.tier, c.age, c.loyalty_member, c.acquisition_channel
        FROM fact_orders o JOIN dim_customer c USING (customer_id)
        ORDER BY o.customer_id, o.order_ts""").df()


def churn_features(O: pd.DataFrame, cutoff: pd.Timestamp, with_label: bool = True) -> pd.DataFrame:
    d = lambda n: cutoff - pd.Timedelta(days=n)
    h = O[O.order_date < cutoff]
    active = h[(h.order_date >= d(365)) & (h.order_status != "Cancelled")].customer_id.unique()
    h = h[h.customer_id.isin(active)].sort_values("order_date", kind="stable").assign(
        is_cancel=lambda x: (x.order_status == "Cancelled").astype(int),
        is_return=lambda x: (x.order_status == "Returned").astype(int),
        is_cod=lambda x: (x.payment_method == "COD").astype(int),
        is_app=lambda x: (x.channel == "App").astype(int),
        is_store=lambda x: (x.channel == "Store").astype(int))
    g = h.groupby("customer_id")
    online = h[(h.channel != "Store") & (h.order_status != "Cancelled")]
    cnt = lambda days: h[h.order_date >= d(days)].groupby("customer_id").size()
    f = pd.DataFrame({
        "recency_days": (cutoff - g.order_date.max()).dt.days,
        "tenure_days": (cutoff - g.order_date.min()).dt.days,
        "frequency": g.size(),
        "orders_90d": cnt(90), "orders_180d": cnt(180), "orders_365d": cnt(365),
        "net_revenue_365d": h[h.order_date >= d(365)].groupby("customer_id").net_revenue.sum(),
        "contribution_365d": h[h.order_date >= d(365)].groupby("customer_id").contribution_margin.sum(),
        "avg_order_value": g.gmv.mean(),
        "discount_rate": g.discount_amount.sum() / (g.gmv.sum() + g.discount_amount.sum()),
        "late_rate": online.groupby("customer_id").is_late.mean(),
        "late_orders": online.groupby("customer_id").is_late.sum(),
        "last_order_late": g.is_late.last(),
        "cancel_rate": g.is_cancel.mean(), "return_rate": g.is_return.mean(), "cod_share": g.is_cod.mean(),
        "app_share": g.is_app.mean(), "store_share": g.is_store.mean(),
        "avg_categories": g.n_categories.mean(),
        "tier": g.tier.first(), "age": g.age.first(), "loyalty_member": g.loyalty_member.first().astype(int),
        "acquisition_channel": g.acquisition_channel.first(),
    }).fillna({"orders_90d": 0, "orders_180d": 0, "orders_365d": 0, "late_rate": 0, "late_orders": 0})
    f["avg_gap_days"] = f.tenure_days / (f.frequency - 1).clip(lower=1)
    f["overdue_ratio"] = f.recency_days / f.avg_gap_days.clip(lower=7)
    f = pd.get_dummies(f, columns=["acquisition_channel"], prefix="acq", dtype=int)
    if with_label:
        fut = O[(O.order_date >= cutoff) & (O.order_date < cutoff + pd.Timedelta(days=CHURN_WINDOW_DAYS))]
        f["churned"] = (~f.index.isin(fut.customer_id.unique())).astype(int)
    return f


def _decile_lift(y, p):
    df = pd.DataFrame({"y": y, "p": p})
    df["decile"] = pd.qcut(df.p.rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
    t = df.groupby("decile").agg(customers=("y", "size"), churners=("y", "sum"), avg_score=("p", "mean"))
    t["churn_rate"] = t.churners / t.customers
    t["lift"] = t.churn_rate / df.y.mean()
    t["cum_capture"] = t.churners.cumsum() / df.y.sum()
    return t.reset_index()


def churn_model(con, offer_cost: float = 250.0, save_rate: float = 0.15):
    O = _orders(con)
    tr, te = churn_features(O, TRAIN_CUTOFF), churn_features(O, TEST_CUTOFF)
    cols = sorted(set(tr.columns) & set(te.columns) - {"churned"})
    Xtr, ytr, Xte, yte = tr[cols], tr.churned, te[cols], te.churned
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                            l2_regularization=1.0, random_state=SEED),
    }
    rows, preds = [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        preds[name] = p
        lift = _decile_lift(yte.values, p)
        rows.append({"model": name, "roc_auc": roc_auc_score(yte, p), "pr_auc": average_precision_score(yte, p),
                     "brier": brier_score_loss(yte, p), "top_decile_lift": lift.lift.iloc[0],
                     "top_30pct_capture": lift.cum_capture.iloc[2], "train_rows": len(Xtr), "test_rows": len(Xte),
                     "test_churn_rate": yte.mean()})
    metrics = pd.DataFrame(rows).round(4)
    best = metrics.sort_values("roc_auc", ascending=False).model.iloc[0]
    lift = _decile_lift(yte.values, preds[best])
    sub = Xte.sample(min(6000, len(Xte)), random_state=SEED)
    pi = permutation_importance(models[best], sub, yte.loc[sub.index], scoring="roc_auc",
                                n_repeats=4, random_state=SEED, n_jobs=1)
    imp = (pd.DataFrame({"feature": cols, "importance": pi.importances_mean, "std": pi.importances_std})
             .sort_values("importance", ascending=False))
    coefs = pd.DataFrame({"feature": cols, "std_coef": models["Logistic Regression"][-1].coef_[0]})
    coefs["odds_ratio_per_sd"] = np.exp(coefs.std_coef)
    coefs = coefs.sort_values("std_coef", key=np.abs, ascending=False)

    # refit on the most recent labelled snapshot and score today's active base
    final = models[best].fit(Xte, yte)
    joblib.dump({"model": final, "features": cols, "model_name": best}, MODELS / "churn_model.joblib")
    now = churn_features(O, SCORE_CUTOFF, with_label=False)
    for c in cols:
        if c not in now:
            now[c] = 0
    now["churn_probability"] = final.predict_proba(now[cols])[:, 1]
    now["expected_90d_contribution"] = now.contribution_365d.clip(lower=0) / 4
    now["value_at_risk"] = now.churn_probability * now.expected_90d_contribution
    now["campaign_net_benefit"] = now.value_at_risk * save_rate - offer_cost
    now["risk_band"] = pd.cut(now.churn_probability, [0, .4, .7, 1], labels=["Low", "Medium", "High"])
    scored = now.reset_index().sort_values("value_at_risk", ascending=False)
    target = scored[scored.campaign_net_benefit > 0]
    summary = {"best_model": best, "scored_customers": int(len(scored)),
               "high_risk_customers": int((scored.risk_band == "High").sum()),
               "contribution_at_risk_90d": float(scored.value_at_risk.sum()),
               "campaign_targets": int(len(target)),
               "campaign_expected_net_benefit": float(target.campaign_net_benefit.sum()),
               "offer_cost": offer_cost, "assumed_save_rate": save_rate}
    metrics.to_csv(TABLES / "churn_model_metrics.csv", index=False)
    lift.round(4).to_csv(TABLES / "churn_decile_lift.csv", index=False)
    imp.round(5).to_csv(TABLES / "churn_feature_importance.csv", index=False)
    coefs.round(4).to_csv(TABLES / "churn_logit_coefficients.csv", index=False)
    keep = ["customer_id", "churn_probability", "risk_band", "value_at_risk", "campaign_net_benefit",
            "recency_days", "frequency", "net_revenue_365d", "late_rate", "tier", "loyalty_member"]
    scored[keep].round(4).to_csv(TABLES / "churn_scored_customers.csv", index=False)
    return {"metrics": metrics, "lift": lift, "importance": imp, "coefs": coefs, "summary": summary,
            "scored": scored[keep], "y_test": yte.values, "p_test": preds[best]}


# =========================================================================== demand forecasting
def _weekly(con):
    df = con.execute("""
        SELECT date_trunc('week', s.order_date)::DATE AS week, p.category,
               sum(s.quantity) AS units, sum(s.gmv) AS gmv
        FROM fact_sales s JOIN dim_product p USING (product_id)
        WHERE s.order_date >= DATE '2023-01-02' AND s.order_date < DATE '2026-11-30'
        GROUP BY 1, 2""").df()
    df["week"] = pd.to_datetime(df.week)
    return df


def _calendar_features(con, weeks: pd.DatetimeIndex):
    pc = con.execute("SELECT * FROM stg_promo_calendar").df()
    days = pd.date_range(weeks.min(), weeks.max() + pd.Timedelta(days=6))
    disc = pd.DataFrame(0.0, index=days, columns=CATEGORIES)
    flags = pd.DataFrame(0, index=days, columns=["festive", "diwali", "major"])
    for r in pc.itertuples():
        m = (days >= r.start_date) & (days <= r.end_date)
        disc.loc[m, r.category] = np.maximum(disc.loc[m, r.category], r.discount_pct)
        if r.event == "Big Festive Sale":
            flags.loc[m, "festive"] = 1
        if r.event == "Diwali Week":
            flags.loc[m, "diwali"] = 1
        if r.event != "Flash Deal":
            flags.loc[m, "major"] = 1
    wk = days - pd.to_timedelta(days.weekday, unit="D")
    return disc.groupby(wk).mean().reindex(weeks), flags.groupby(wk).sum().reindex(weeks)


def _samples(Y, disc, flags, weeks, origins, horizons, max_week):
    """Direct multi-horizon design matrix. Target = log(y_w / level at origin)."""
    C, rows, meta, tgt = Y.shape[1], [], [], []
    for o in origins:
        lvl, lvl_ly = Y[o - 4:o].mean(0) + 1, Y[o - 56:o - 52].mean(0) + 1
        for h in horizons:
            w = o + h - 1
            if w > max_week:
                continue
            for c in range(C):
                rows.append([c, h, weeks[w].isocalendar()[1], weeks[w].month,
                             np.log((Y[w - 52, c] + 1) / lvl_ly[c]),
                             np.log((Y[w - 53:w - 50, c].mean() + 1) / lvl_ly[c]),
                             np.log(lvl[c] / lvl_ly[c]),
                             disc[w, c], disc[w - 52, c], *flags[w], *flags[w - 52]])
                meta.append((o, h, w, c, lvl[c]))
                tgt.append(np.log((Y[w, c] + 1) / lvl[c]) if w < len(Y) else np.nan)
    X = np.array(rows, dtype=float)
    return X, np.array(tgt), pd.DataFrame(meta, columns=["origin", "h", "week_idx", "cat", "level"])


FEATURES = ["category", "horizon", "iso_week", "month", "ly_ratio", "ly_ratio_smooth", "yoy_growth",
            "discount", "discount_ly", "festive_days", "diwali_days", "major_event_days",
            "festive_days_ly", "diwali_days_ly", "major_event_days_ly"]


def _gbm():
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20,
                                         l2_regularization=1.0, categorical_features=[0], random_state=SEED)


def _wape(y, f):
    return np.abs(y - f).sum() / y.sum()


def forecast(con, target: str = "units", holdout: int = 26):
    wk = _weekly(con)
    Ydf = wk.pivot(index="week", columns="category", values=target)[CATEGORIES].sort_index().fillna(0)
    W = len(Ydf)
    all_weeks = pd.date_range(Ydf.index.min(), periods=W + FORECAST_WEEKS, freq="7D")
    disc_df, flag_df = _calendar_features(con, all_weeks)
    Y, disc, flags = Ydf.values.astype(float), disc_df.values, flag_df.values
    T0 = W - holdout

    # ---- back-test (origin T0, horizons 1..26) ----
    Xtr, ytr, _ = _samples(Y, disc, flags, all_weeks, range(56, T0), range(1, holdout + 1), T0 - 1)
    Xte, yte, mte = _samples(Y, disc, flags, all_weeks, [T0], range(1, holdout + 1), W - 1)
    gbm = _gbm().fit(Xtr, ytr)
    mte["gbm"] = mte.level * np.exp(gbm.predict(Xte)) - 1
    mte["actual"] = Y[mte.week_idx, mte.cat]
    lvl, lvl_ly = Y[T0 - 4:T0].mean(0) + 1, Y[T0 - 56:T0 - 52].mean(0) + 1
    mte["seasonal_naive"] = (Y[mte.week_idx - 52, mte.cat] + 1) * (lvl / lvl_ly)[mte.cat] - 1
    hw = np.zeros((holdout, len(CATEGORIES)))
    for c in range(len(CATEGORIES)):
        fit = ExponentialSmoothing(np.log1p(Y[:T0, c]), trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=52, initialization_method="estimated").fit()
        hw[:, c] = np.expm1(fit.forecast(holdout))
    mte["holt_winters"] = hw[mte.week_idx - T0, mte.cat]
    mte["category"] = np.array(CATEGORIES)[mte.cat]
    mte["week"] = all_weeks[mte.week_idx]
    models = ["seasonal_naive", "holt_winters", "gbm"]
    acc = []
    for cat, g in list(mte.groupby("category")) + [("ALL CATEGORIES", mte)]:
        for m in models:
            acc.append({"category": cat, "model": m, "wape": _wape(g.actual, g[m]),
                        "bias": (g[m] - g.actual).sum() / g.actual.sum()})
    acc = pd.DataFrame(acc).round(4)

    # ---- production forecast: refit on everything, forecast next 13 weeks ----
    Xall, yall, _ = _samples(Y, disc, flags, all_weeks, range(56, W), range(1, holdout + 1), W - 1)
    final = _gbm().fit(Xall, yall)
    Xf, _, mf = _samples(Y, disc, flags, all_weeks, [W], range(1, FORECAST_WEEKS + 1), W + FORECAST_WEEKS - 1)
    mf["forecast"] = mf.level * np.exp(final.predict(Xf)) - 1
    res = np.log1p(mte.actual) - np.log1p(mte.gbm)
    q = mte.assign(r=res).groupby("cat").r.quantile([.1, .9]).unstack()
    mf["p10"] = (mf.forecast + 1) * np.exp(q.loc[mf.cat, 0.1].values) - 1
    mf["p90"] = (mf.forecast + 1) * np.exp(q.loc[mf.cat, 0.9].values) - 1
    mf["category"] = np.array(CATEGORIES)[mf.cat]
    mf["week"] = all_weeks[mf.week_idx]
    fc = mf[["week", "category", "h", "forecast", "p10", "p90"]].round(1)
    hist = Ydf.reset_index().melt(id_vars="week", var_name="category", value_name="actual")
    back = mte[["week", "category", "actual"] + models].round(1)
    tag = target
    acc.to_csv(TABLES / f"forecast_accuracy_{tag}.csv", index=False)
    fc.to_csv(TABLES / f"forecast_next13w_{tag}.csv", index=False)
    back.to_csv(TABLES / f"forecast_backtest_{tag}.csv", index=False)
    out = {"accuracy": acc, "forecast": fc, "backtest": back, "history": hist}
    if target == "units":
        out["inventory"] = _inventory_plan(fc, mte)
    return out


def _inventory_plan(fc, bt, lead_time_weeks: int = 2, z: float = 1.645):
    sigma = bt.assign(e=bt.actual - bt.gbm).groupby("category").e.std()
    p = fc.groupby("category").agg(next13w_units=("forecast", "sum"), avg_weekly=("forecast", "mean"),
                                   peak_week_units=("forecast", "max")).reset_index()
    peak = fc.loc[fc.groupby("category").forecast.idxmax(), ["category", "week"]].rename(columns={"week": "peak_week"})
    p = p.merge(peak, on="category")
    p["forecast_error_sd"] = p.category.map(sigma)
    p["safety_stock"] = np.ceil(z * p.forecast_error_sd * np.sqrt(lead_time_weeks))
    p["reorder_point"] = np.ceil(p.avg_weekly * lead_time_weeks + p.safety_stock)
    p["service_level"] = "95%"
    p["lead_time_weeks"] = lead_time_weeks
    p = p.round(1)
    p.to_csv(TABLES / "inventory_plan.csv", index=False)
    return p
