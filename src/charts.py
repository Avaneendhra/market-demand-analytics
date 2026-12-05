"""Static, publication-quality matplotlib charts (used by README, executive report and Excel)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd

from .config import FIG

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e4e7eb"
ACCENT, ACCENT2, WARN, GOOD = "#0b6e69", "#7fb8b4", "#c2410c", "#2f855a"
PALETTE = ["#0b6e69", "#c2410c", "#3d5a80", "#b7791f", "#6b46c1", "#2f855a", "#9b2c2c"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "axes.axisbelow": True, "figure.dpi": 110, "savefig.bbox": "tight", "savefig.dpi": 150,
})
crore = mt.FuncFormatter(lambda x, _: f"₹{x / 1e7:,.1f} Cr")


def _save(fig, name):
    path = FIG / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def monthly_trend(m):
    m = m.copy(); m["month"] = pd.to_datetime(m.month)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(m.month, m.net_revenue, width=24, color=ACCENT, alpha=.9, label="Net revenue")
    ax.yaxis.set_major_formatter(crore)
    ax2 = ax.twinx(); ax2.grid(False)
    yo = m[m.month >= "2025-01-01"]          # 2023 base is tiny (launch year) -> YoY only meaningful from 2025
    ax2.plot(yo.month, yo.yoy_growth * 100, color=WARN, lw=2, marker="o", ms=3, label="YoY growth % (2025+)")
    ax2.set_ylim(0, max(120, yo.yoy_growth.max() * 130))
    ax2.yaxis.set_major_formatter(mt.PercentFormatter()); ax2.spines["right"].set_visible(True)
    ax.set_title("Monthly net revenue and YoY growth — festive peaks every Oct/Nov")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    return _save(fig, "01_monthly_revenue_trend")


def category_seasonality(weekly):
    w = weekly.copy(); w["month"] = pd.to_datetime(w.week).dt.month
    wk = pd.to_datetime(w.week)
    piv = w[(wk >= "2024-01-01") & (wk < "2026-01-01")].groupby(["category", "month"]).units.sum().unstack()
    idx = piv.div(piv.mean(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(idx.values, cmap="BrBG", vmin=0.3, vmax=1.7, aspect="auto")
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_yticks(range(len(idx)), idx.index); ax.grid(False)
    for i in range(idx.shape[0]):
        for j in range(12):
            ax.text(j, i, f"{idx.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color=INK)
    fig.colorbar(im, ax=ax, label="Demand index (1.0 = avg month)")
    ax.set_title("Category demand seasonality index (units, full years 2024-2025)")
    return _save(fig, "02_category_seasonality")


def cohort_heatmap(mat):
    m = mat.iloc[-24:-1, 1:13]
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(m.values * 100, cmap="GnBu", aspect="auto", vmin=0, vmax=45)
    ax.set_xticks(range(m.shape[1]), [f"M{c}" for c in m.columns]); ax.set_yticks(range(len(m)), m.index)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if not np.isnan(m.values[i, j]):
                ax.text(j, i, f"{m.values[i, j] * 100:.0f}", ha="center", va="center", fontsize=7, color=INK)
    fig.colorbar(im, ax=ax, label="% of cohort ordering in month N")
    ax.set_title("Monthly cohort retention (first-order cohorts)")
    return _save(fig, "03_cohort_retention")


def rfm_chart(seg):
    s = seg.sort_values("revenue_share")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(s))
    ax.barh(y - .2, s.customer_share * 100, height=.38, color=ACCENT2, label="% of customers")
    ax.barh(y + .2, s.revenue_share * 100, height=.38, color=ACCENT, label="% of revenue")
    ax.set_yticks(y, s.segment); ax.xaxis.set_major_formatter(mt.PercentFormatter())
    ax.legend(loc="lower right"); ax.set_title("RFM segments: customer share vs revenue share")
    return _save(fig, "04_rfm_segments")


def forecast_chart(fu):
    h = fu["history"].groupby("week").actual.sum()
    b = fu["backtest"].groupby("week")[["actual", "seasonal_naive", "holt_winters", "gbm"]].sum()
    f = fu["forecast"].groupby("week")[["forecast", "p10", "p90"]].sum()
    h = h[h.index >= pd.Timestamp("2025-06-01")]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(h.index, h.values, color=INK, lw=1.6, label="Actual units")
    ax.plot(b.index, b.seasonal_naive, color=MUTED, lw=1.2, ls=":", label="Seasonal naive (back-test)")
    ax.plot(b.index, b.holt_winters, color=PALETTE[2], lw=1.2, ls="--", label="Holt-Winters (back-test)")
    ax.plot(b.index, b.gbm, color=ACCENT, lw=2, label="Global GBM (back-test)")
    ax.plot(f.index, f.forecast, color=WARN, lw=2.2, label="13-week forecast")
    ax.fill_between(f.index, f.p10, f.p90, color=WARN, alpha=.15, label="P10-P90 interval")
    ax.axvline(b.index.min(), color=GRID, lw=1); ax.axvline(f.index.min(), color=GRID, lw=1)
    ax.set_title("Weekly demand (units, all categories): 26-week back-test and 13-week forecast")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    return _save(fig, "05_demand_forecast")


def elasticity_chart(el):
    e = el.sort_values("estimated_elasticity")
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(e))
    ax.errorbar(e.estimated_elasticity, y, xerr=[e.estimated_elasticity - e.ci_low, e.ci_high - e.estimated_elasticity],
                fmt="o", color=ACCENT, ecolor=ACCENT2, capsize=3, label="Estimated (95% CI)")
    ax.scatter(e.true_elasticity_simulated, y, marker="x", color=WARN, label="Simulated ground truth")
    ax.axvline(0, color=MUTED, lw=.8); ax.set_yticks(y, e.category)
    ax.set_xlabel("Price elasticity of demand (log-log, HC3 robust)"); ax.legend(loc="lower right")
    ax.set_title("Price elasticity by category: estimate vs ground truth")
    return _save(fig, "06_price_elasticity")


def ab_chart(res):
    r = res.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    y = np.arange(len(r))
    lo = (r.ci_low_pp / 100) / r.control_cr * 100; hi = (r.ci_high_pp / 100) / r.control_cr * 100
    colors = [GOOD if s else MUTED for s in r.significant]
    ax.errorbar(r.rel_lift * 100, y, xerr=[r.rel_lift * 100 - lo, hi - r.rel_lift * 100], fmt="none", ecolor=GRID, lw=6)
    ax.scatter(r.rel_lift * 100, y, color=colors, s=50, zorder=3)
    ax.axvline(0, color=INK, lw=.8); ax.set_yticks(y, r.segment); ax.xaxis.set_major_formatter(mt.PercentFormatter())
    ax.set_title("Checkout redesign A/B test: relative conversion lift (95% CI)")
    return _save(fig, "07_ab_test")


def late_delivery_chart(ld):
    d = ld[ld.tier != "All tiers"]
    piv = d.pivot(index="tier", columns="first_delivery", values="repeat_rate_90d")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(piv))
    ax.bar(x - .2, piv["On time"] * 100, .38, color=ACCENT, label="First delivery on time")
    ax.bar(x + .2, piv["Late"] * 100, .38, color=WARN, label="First delivery late")
    ax.set_xticks(x, piv.index); ax.yaxis.set_major_formatter(mt.PercentFormatter()); ax.legend()
    ax.set_title("90-day repeat-purchase rate after the first order")
    return _save(fig, "08_late_delivery_impact")


def ltv_cac_chart(u):
    u = u.dropna(subset=["cac"]).sort_values("ltv_to_cac")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(u.acquisition_channel, u.ltv_to_cac, color=[WARN if v < 3 else ACCENT for v in u.ltv_to_cac])
    ax.axvline(3, color=INK, ls="--", lw=1); ax.text(3.05, -.4, "3x rule of thumb", color=MUTED, fontsize=8)
    for i, (v, c) in enumerate(zip(u.ltv_to_cac, u.cac)):
        ax.text(v + .05, i, f"{v:.1f}x  (CAC ₹{c:,.0f})", va="center", fontsize=8, color=INK)
    ax.set_title("12-month contribution LTV : CAC by acquisition channel")
    return _save(fig, "09_ltv_cac")


def churn_chart(ch):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    lt = ch["lift"]
    a1.bar(lt.decile, lt.churn_rate * 100, color=ACCENT)
    a1.axhline(ch["y_test"].mean() * 100, color=WARN, ls="--", lw=1, label="Base rate")
    a1.set_xticks(lt.decile); a1.set_xlabel("Risk decile (1 = highest score)")
    a1.yaxis.set_major_formatter(mt.PercentFormatter()); a1.legend()
    a1.set_title("Out-of-time churn rate by predicted risk decile")
    imp = ch["importance"].head(10).iloc[::-1]
    a2.barh(imp.feature, imp.importance, color=ACCENT2)
    a2.set_title("Top drivers (permutation importance, ΔAUC)")
    return _save(fig, "10_churn_model")


def city_chart(c):
    fig, ax = plt.subplots(figsize=(10, 5))
    sc = ax.scatter(c.yoy_growth * 100, c.ltm_revenue / 1e7, s=c.ltm_customers / 8, c=c.late_rate * 100,
                    cmap="RdYlGn_r", vmin=5, vmax=25, alpha=.85, edgecolor="white")
    fig.colorbar(sc, ax=ax, label="Late-delivery rate %")
    fig.canvas.draw()
    placed, k = [], fig.dpi / 72                  # greedy label repulsion (display px; offsets in points)
    for r in c.sort_values("ltm_revenue", ascending=False).itertuples():
        px, py = ax.transData.transform((r.yoy_growth * 100, r.ltm_revenue / 1e7))
        w, h = len(r.city) * 4.4, 9
        for dy in (4, -12, 14, -22, 24, -32, 34, -42, 44):
            box = (px + 5 * k, py + dy * k, px + (5 + w) * k, py + (dy + h) * k)
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                break
        placed.append(box)
        ax.annotate(r.city, (r.yoy_growth * 100, r.ltm_revenue / 1e7), xytext=(5, dy), textcoords="offset points",
                    fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=GRID, lw=.6) if abs(dy) > 4 else None)
    ax.xaxis.set_major_formatter(mt.PercentFormatter()); ax.set_xlabel("Revenue growth, last 12m vs prior 12m")
    ax.set_ylabel("Last-12-month net revenue (₹ Cr)")
    ax.set_title("City market map: growth vs scale (bubble = customers, colour = late deliveries)")
    return _save(fig, "11_city_opportunity")


def build_all(R):
    s = R["sql"]
    return [monthly_trend(s["01_monthly_kpis"]), category_seasonality(R["weekly"]), cohort_heatmap(R["cohort_mat"]),
            rfm_chart(R["rfm_seg"]), forecast_chart(R["fc_units"]), elasticity_chart(R["elasticity"]),
            ab_chart(R["ab_res"]), late_delivery_chart(s["08_late_delivery_impact"]),
            ltv_cac_chart(s["09_channel_ltv_cac"]), churn_chart(R["churn"]), city_chart(R["city"])]
