"""Self-contained interactive HTML dashboard (Plotly, works offline) — a 'Monitor' surface:
KPI strip + six analytical tabs; every chart is paired with the decision it supports."""
import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import CATEGORIES, COMPANY, DOCS, REPORTS
from .report import cr, insights, pct

INK, MUTED, LINE = "#1f2933", "#66707c", "#e3e1da"
ACC, ACC2, WARN, GOOD = "#0b6e69", "#8cc2be", "#c2410c", "#2f855a"
PAL = ["#0b6e69", "#c2410c", "#3d5a80", "#b7791f", "#6b46c1", "#2f855a", "#9b2c2c", "#4a5568"]


def _style(fig, h=330, legend=True):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=52, r=18, t=12, b=36),
                      font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=12, color=INK),
                      colorway=PAL, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=legend, legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=11)),
                      hoverlabel=dict(font_size=12))
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#efede7", zeroline=False, tickfont=dict(color=MUTED))
    return fig


def _label_positions(x, y, labels, w_px=1000, h_px=430):
    """Greedy, collision-avoiding Plotly textposition per point (Plotly has no label repulsion)."""
    nx = (x - x.min()) / (np.ptp(x) or 1) * w_px * .9
    ny = (y - y.min()) / (np.ptp(y) or 1) * h_px * .8
    opts = {"top center": (0, 12), "bottom center": (0, -12), "middle right": (1, 0), "middle left": (-1, 0),
            "top right": (1, 12), "bottom right": (1, -12), "top left": (-1, 12), "bottom left": (-1, -12)}
    placed, out = [], []
    for xi, yi, lab in zip(nx, ny, labels):
        w, h = len(lab) * 6.6, 13
        for pos, (sx, dy) in opts.items():
            cx = xi + sx * (w / 2 + 9)
            box = (cx - w / 2, yi + dy - h / 2, cx + w / 2, yi + dy + h / 2)
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                break
        placed.append(box); out.append(pos)
    return out


# ----------------------------------------------------------------------------- figures
def figures(R):
    s, F = R["sql"], {}
    m = s["01_monthly_kpis"].copy(); m["month"] = pd.to_datetime(m.month)
    f = make_subplots(specs=[[{"secondary_y": True}]])
    f.add_bar(x=m.month, y=m.net_revenue / 1e7, name="Net revenue (₹ Cr)", marker_color=ACC,
              hovertemplate="%{x|%b %Y}: ₹%{y:.2f} Cr<extra></extra>")
    f.update_yaxes(title="₹ Cr", secondary_y=False)
    f.add_scatter(x=m.month, y=m.gross_margin_pct, name="Gross margin %", line=dict(color=WARN, width=2), secondary_y=True)
    f.update_yaxes(tickformat=".0%", secondary_y=True, showgrid=False)
    F["rev_trend"] = _style(f)

    cat = s["02_category_performance"]
    f = go.Figure([go.Bar(x=g.year.astype(str), y=g.net_revenue / 1e7, name=c, hovertemplate=c + ": ₹%{y:.2f} Cr<extra></extra>")
                   for c, g in cat.groupby("category")])
    f.update_layout(barmode="stack"); f.update_yaxes(title="₹ Cr"); F["cat_year"] = _style(f)

    tg = s["05_tier_region_growth"]; tg = tg[tg.region == "All regions"]
    f = go.Figure([go.Bar(x=g.year.astype(str), y=g.share_of_year, name=t, text=[pct(v, 0) for v in g.share_of_year],
                          textposition="inside") for t, g in tg.groupby("tier")])
    f.update_layout(barmode="stack"); f.update_yaxes(tickformat=".0%"); F["tier_share"] = _style(f)

    # demand & forecast with category selector
    fu = R["fc_units"]
    hist, back, fc = fu["history"], fu["backtest"], fu["forecast"]
    f, buttons, per = go.Figure(), [], 6
    for i, c in enumerate(["All categories"] + CATEGORIES):
        hh = hist if i == 0 else hist[hist.category == c]
        bb = back if i == 0 else back[back.category == c]
        ff = fc if i == 0 else fc[fc.category == c]
        hh = hh.groupby("week").actual.sum(); hh = hh[hh.index >= pd.Timestamp("2025-01-01")]
        bb = bb.groupby("week")[["holt_winters", "seasonal_naive", "gbm"]].sum()
        ff = ff.groupby("week")[["forecast", "p10", "p90"]].sum()
        v = i == 0
        f.add_scatter(x=hh.index, y=hh.values, name="Actual", line=dict(color=INK, width=1.6), visible=v)
        f.add_scatter(x=bb.index, y=bb.seasonal_naive, name="Seasonal naive", line=dict(color=MUTED, dash="dot"), visible=v)
        f.add_scatter(x=bb.index, y=bb.holt_winters, name="Holt-Winters", line=dict(color=PAL[2], dash="dash"), visible=v)
        f.add_scatter(x=bb.index, y=bb.gbm, name="Global GBM (back-test)", line=dict(color=ACC, width=2.2), visible=v)
        f.add_scatter(x=list(ff.index) + list(ff.index[::-1]), y=list(ff.p90) + list(ff.p10[::-1]), fill="toself",
                      fillcolor="rgba(194,65,12,.14)", line=dict(width=0), name="P10–P90", hoverinfo="skip", visible=v)
        f.add_scatter(x=ff.index, y=ff.forecast, name="13-week forecast", line=dict(color=WARN, width=2.4), visible=v)
        vis = [False] * (per * (len(CATEGORIES) + 1)); vis[i * per:(i + 1) * per] = [True] * per
        buttons.append(dict(label=c, method="update", args=[{"visible": vis}]))
    f.update_layout(updatemenus=[dict(buttons=buttons, x=0, y=1.16, xanchor="left", bgcolor="white",
                                      bordercolor=LINE, font=dict(size=11))])
    F["forecast"] = _style(f, 400); F["forecast"].update_layout(margin=dict(t=46))

    acc = fu["accuracy"]
    names = {"gbm": "Global GBM", "holt_winters": "Holt-Winters", "seasonal_naive": "Seasonal naive"}
    f = go.Figure([go.Bar(y=g.category, x=g.wape, name=names[mname], marker_color=col, orientation="h")
                   for (mname, g), col in zip(acc.groupby("model"), [ACC, PAL[2], MUTED])])
    f.update_xaxes(tickformat=".0%", title="WAPE (lower is better)"); f.update_yaxes(autorange="reversed")
    F["fc_acc"] = _style(f, 420); F["fc_acc"].update_layout(margin=dict(l=150, b=40), legend=dict(y=-0.22))

    w = hist.copy(); w["month"] = pd.to_datetime(w.week).dt.month
    wk = pd.to_datetime(w.week)
    piv = w[(wk >= "2024-01-01") & (wk < "2026-01-01")].groupby(["category", "month"]).actual.sum().unstack()
    idx = piv.div(piv.mean(axis=1), axis=0)
    f = go.Figure(go.Heatmap(z=idx.values, x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                             y=idx.index, colorscale="BrBG", zmin=.3, zmax=1.7, text=np.round(idx.values, 2),
                             texttemplate="%{text}", colorbar=dict(title="index")))
    f.update_xaxes(tickangle=0); F["season"] = _style(f, 330, legend=False)
    F["season"].update_layout(margin=dict(l=150))

    # customers
    mat = R["cohort_mat"].iloc[-24:-1, 1:13]
    f = go.Figure(go.Heatmap(z=mat.values, x=[f"M{c}" for c in mat.columns], y=mat.index, colorscale="GnBu",
                             zmin=0, zmax=.45, text=np.where(np.isnan(mat.values), "", np.char.mod("%.0f", np.nan_to_num(mat.values * 100))),
                             texttemplate="%{text}", hoverongaps=False,
                             colorbar=dict(title="%", tickformat=".0%")))
    f.update_yaxes(autorange="reversed"); F["cohort"] = _style(f, 430, legend=False)

    rc = R["ret_by_ch"]
    f = go.Figure([go.Scatter(x=g.month_number, y=g.retention_rate, name=c, mode="lines+markers")
                   for c, g in rc.groupby("acquisition_channel")])
    f.update_xaxes(title="Months after first order", tickvals=[1, 3, 6, 12]); f.update_yaxes(tickformat=".0%")
    F["ret_ch"] = _style(f)

    u = s["09_channel_ltv_cac"].dropna(subset=["cac"]).sort_values("ltv_to_cac")
    f = go.Figure(go.Bar(y=u.acquisition_channel, x=u.ltv_to_cac, orientation="h",
                         marker_color=[WARN if v < 3 else ACC for v in u.ltv_to_cac],
                         text=[f"{v:.1f}x · CAC ₹{c:,.0f}" for v, c in zip(u.ltv_to_cac, u.cac)], textposition="outside"))
    f.add_vline(x=3, line_dash="dash", line_color=MUTED); f.update_xaxes(range=[0, u.ltv_to_cac.max() * 1.55])
    F["ltv_cac"] = _style(f, legend=False); F["ltv_cac"].update_layout(margin=dict(l=100))

    seg = R["rfm_seg"].sort_values("revenue_share")
    f = go.Figure([go.Bar(y=seg.segment, x=seg.customer_share, name="% customers", orientation="h", marker_color=ACC2),
                   go.Bar(y=seg.segment, x=seg.revenue_share, name="% revenue", orientation="h", marker_color=ACC)])
    f.update_xaxes(tickformat=".0%"); F["rfm"] = _style(f)

    ch = R["churn"]
    lt = ch["lift"]
    f = make_subplots(cols=2, subplot_titles=("Churn rate by risk decile (out-of-time)", "Top drivers (ΔAUC)"))
    f.add_bar(x=lt.decile, y=lt.churn_rate, marker_color=ACC, name="Churn rate", row=1, col=1)
    f.add_hline(y=float(np.mean(ch["y_test"])), line_dash="dash", line_color=WARN, row=1, col=1)
    imp = ch["importance"].head(8).iloc[::-1]
    f.add_bar(y=imp.feature, x=imp.importance, orientation="h", marker_color=ACC2, name="Importance", row=1, col=2)
    f.update_yaxes(tickformat=".0%", row=1, col=1); F["churn"] = _style(f, 340, legend=False)

    # pricing & promotions
    el = R["elasticity"].sort_values("estimated_elasticity")
    f = go.Figure([go.Scatter(x=el.estimated_elasticity, y=el.category, mode="markers", name="Estimated (95% CI)",
                              marker=dict(color=ACC, size=10),
                              error_x=dict(type="data", symmetric=False, array=el.ci_high - el.estimated_elasticity,
                                           arrayminus=el.estimated_elasticity - el.ci_low, color=ACC2)),
                   go.Scatter(x=el.true_elasticity_simulated, y=el.category, mode="markers", name="Simulated truth",
                              marker=dict(color=WARN, symbol="x", size=10))])
    f.add_vline(x=0, line_color=MUTED); F["elasticity"] = _style(f)

    ev = s["10_sale_event_uplift"]
    f = go.Figure([go.Scatter(x=g.gmv_uplift, y=g.event_margin_pct, mode="markers", name=e, customdata=g.year,
                              marker=dict(size=12, line=dict(color="white", width=1)),
                              hovertemplate=e + " %{customdata}<br>GMV uplift %{x:.0%}<br>Margin %{y:.1%}<extra></extra>")
                   for e, g in ev.groupby("event")])
    f.add_hline(y=0, line_color=WARN, line_dash="dot"); f.add_vline(x=0, line_color=MUTED)
    f.update_xaxes(tickformat=".0%", title="Daily GMV uplift vs 28-day baseline")
    f.update_yaxes(tickformat=".0%", title="Gross margin during event"); F["events"] = _style(f, 380)
    F["events"].update_layout(legend=dict(orientation="v", x=1.02, y=1, font=dict(size=11)), margin=dict(r=170))

    # experiment
    ab = R["ab_res"]
    dv = ab[ab.segment.str.startswith("device") | (ab.segment == "All sessions")]
    f = go.Figure([go.Bar(x=dv.segment, y=dv.control_cr, name="Control", marker_color=ACC2),
                   go.Bar(x=dv.segment, y=dv.treatment_cr, name="Treatment", marker_color=ACC,
                          text=[f"{v:+.1%}{' *' if s_ else ''}" for v, s_ in zip(dv.rel_lift, dv.significant)],
                          textposition="outside")])
    f.update_yaxes(tickformat=".1%", title="Conversion rate"); F["ab"] = _style(f)
    dl = R["ab_daily"]
    f = go.Figure(go.Scatter(x=dl.day, y=dl.cumulative_rel_lift, mode="lines+markers", line=dict(color=ACC)))
    f.add_hline(y=0, line_color=MUTED); f.update_yaxes(tickformat=".0%", title="Cumulative relative lift")
    F["ab_daily"] = _style(f, legend=False)

    # markets & ops
    c = R["city"].sort_values("ltm_revenue", ascending=False)
    f = go.Figure(go.Scatter(x=c.yoy_growth, y=c.ltm_revenue / 1e7, mode="markers+text", text=c.city,
                             textposition=_label_positions(c.yoy_growth.values, c.ltm_revenue.values / 1e7, c.city.values),
                             marker=dict(size=np.sqrt(c.ltm_customers) / 1.6, color=c.late_rate, colorscale="RdYlGn_r",
                                         cmin=.05, cmax=.25, colorbar=dict(title="Late %", tickformat=".0%"),
                                         line=dict(color="white", width=1)),
                             customdata=np.c_[c.tier, c.recommendation],
                             hovertemplate="%{text} (Tier %{customdata[0]})<br>Growth %{x:.0%}<br>LTM ₹%{y:.2f} Cr<br>%{customdata[1]}<extra></extra>"))
    f.update_xaxes(tickformat=".0%", title="Revenue growth (LTM vs prior 12m)"); f.update_yaxes(title="LTM net revenue (₹ Cr)")
    F["city"] = _style(f, 430, legend=False)
    ld = s["08_late_delivery_impact"]; ld = ld[ld.tier != "All tiers"]
    f = go.Figure([go.Bar(x=g.tier, y=g.repeat_rate_90d, name=f"First delivery {k.lower()}",
                          marker_color=ACC if k == "On time" else WARN) for k, g in ld.groupby("first_delivery")])
    f.update_yaxes(tickformat=".0%", title="90-day repeat rate"); F["late"] = _style(f)
    pr = s["07_payment_risk"]; pr = pr[pr.tier.isna() & pr.payment_method.notna()].sort_values("failed_order_rate")
    f = go.Figure([go.Bar(y=pr.payment_method, x=pr.cancel_rate, name="Cancelled / RTO", orientation="h", marker_color=WARN),
                   go.Bar(y=pr.payment_method, x=pr.return_rate, name="Returned", orientation="h", marker_color="#e8a27c")])
    f.update_layout(barmode="stack"); f.update_xaxes(tickformat=".0%"); F["payment"] = _style(f)
    return F


# ----------------------------------------------------------------------------- html helpers
def _table(df, fmt=None, max_rows=12):
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c)).replace('_', ' ')}</th>" for c in df.columns)
    body = ""
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            txt = fmt[c](v) if c in fmt and pd.notna(v) else ("—" if pd.isna(v) else v)
            num = isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            cells.append(f"<td class='{'num' if num else ''}'>{html.escape(str(txt))}</td>")
        body += "<tr>" + "".join(cells) + "</tr>"
    return f"<div class='tbl'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _card(title, takeaway, inner, wide=False):
    return (f"<section class='card{' wide' if wide else ''}'><header><h3>{html.escape(title)}</h3>"
            f"<p>{html.escape(takeaway)}</p></header>{inner}</section>")


def _plot(pid):
    return f"<div class='plot' id='{pid}'></div>"


def build(R, path=REPORTS / "dashboard.html"):
    F, k, ins = figures(R), R["kpis"], {x["area"]: x for x in insights(R)}
    try:
        from plotly.offline import get_plotlyjs
        plotly_js = f"<script>{get_plotlyjs()}</script>"
    except Exception:  # pragma: no cover
        plotly_js = "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
    kpis = [("Net revenue · LTM", cr(k["ltm_net_revenue"]), f"YTD {k['ytd_yoy_growth']:+.1%} YoY"),
            ("Orders · LTM", f"{k['ltm_orders']:,.0f}", f"AOV ₹{k['ltm_aov']:,.0f}"),
            ("Active customers", f"{k['ltm_customers']:,.0f}", f"Repeat rate {pct(k['repeat_customer_rate'], 0)}"),
            ("Gross margin", pct(k["ltm_gm_pct"]), f"Contribution {pct(k['ltm_cm_pct'])}"),
            ("Late deliveries", pct(k["ltm_late_rate"]), "online, non-cancelled"),
            ("Failed orders", pct(k["ltm_fail_rate"]), "cancelled + returned"),
            ("Forecast WAPE", pct(R["fc_units"]["accuracy"].query("category == 'ALL CATEGORIES' and model == 'gbm'").wape.iloc[0]),
             "26-week back-test"),
            ("Churn model AUC", f"{R['churn']['metrics'].roc_auc.max():.3f}", "out-of-time")]
    strip = "".join(f"<div class='kpi'><span>{a}</span><strong>{b}</strong><em>{c}</em></div>" for a, b, c in kpis)

    def findings(*areas):
        items = "".join(f"<li><b>{html.escape(ins[a]['headline'])}</b><span>{html.escape(ins[a]['detail'])}</span>"
                        f"<i>→ {html.escape(ins[a]['action'])}</i></li>" for a in areas)
        return f"<aside class='findings'><h3>What this means</h3><ol>{items}</ol></aside>"

    inr = lambda v: f"₹{v:,.0f}"
    p1 = lambda v: f"{v:.1%}"
    inv = R["fc_units"]["inventory"][["category", "next13w_units", "avg_weekly", "peak_week", "safety_stock", "reorder_point"]].copy()
    inv["peak_week"] = pd.to_datetime(inv.peak_week).dt.strftime("%d %b %Y")
    seg = R["rfm_seg"][["segment", "customers", "revenue_share", "recommended_action"]]
    rules = R["basket"].query("lift >= 1.5").drop_duplicates("pair_orders")[["antecedent", "consequent", "support", "confidence", "lift"]]
    disc = R["elasticity"][["category", "estimated_elasticity", "units_uplift_10pct_off", "gross_profit_change_10pct_off",
                            "breakeven_elasticity_10pct_off"]].set_axis(
        ["category", "elasticity", "units_uplift", "gross_profit_change", "breakeven_elasticity"], axis=1)
    disc["breakeven_elasticity"] = -disc.breakeven_elasticity
    abt = R["ab_res"].assign(ci=lambda d: [f"[{lo:+.2f}, {hi:+.2f}] pp" for lo, hi in zip(d.ci_low_pp, d.ci_high_pp)])[
        ["segment", "control_cr", "treatment_cr", "rel_lift", "ci", "p_value", "rps_diff", "mde_abs_pp_80power"]].set_axis(
        ["segment", "control CR", "treatment CR", "relative lift", "95% CI (abs.)", "p-value", "revenue/session Δ",
         "MDE @ 80% power"], axis=1)
    city = R["city"][["city", "tier", "ltm_revenue", "yoy_growth", "late_rate", "cod_share", "opportunity_score", "recommendation"]]
    risk = R["churn"]["scored"].head(10)[["customer_id", "churn_probability", "value_at_risk", "recency_days", "frequency", "tier"]]

    # ---- card captions are computed from the results (nothing hard-coded) ----
    s_, ch_ = R["sql"], R["churn"]
    MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    tg_ = s_["05_tier_region_growth"]; tg_ = tg_[tg_.region == "All regions"]
    t_share = lambda y: tg_[(tg_.year == y) & (tg_.tier != "Tier 1")].share_of_year.sum()
    y0, y1 = int(tg_.year.min()), int(tg_.year.max())
    acc_all = R["fc_units"]["accuracy"].query("category == 'ALL CATEGORIES'").set_index("model").wape
    mnames = {"gbm": "Global GBM", "holt_winters": "Holt-Winters", "seasonal_naive": "Seasonal naive"}
    best_m = acc_all.idxmin()
    hw_ = R["fc_units"]["history"].assign(week=lambda d: pd.to_datetime(d.week))
    hw_ = hw_[(hw_.week >= "2024-01-01") & (hw_.week < "2026-01-01")]
    pk = hw_.groupby(["category", hw_.week.dt.month]).actual.sum().groupby(level=0).idxmax()
    mat_ = R["cohort_mat"]
    m12 = R["ret_by_ch"].query("month_number == 12").set_index("acquisition_channel").retention_rate
    seg_ = R["rfm_seg"].set_index("segment")
    imp_ = ch_["importance"].feature.tolist()
    late_rank = imp_.index("last_order_late") + 1 if "last_order_late" in imp_ else None
    dl_ = R["ab_daily"].cumulative_rel_lift
    nov_p = R["ab_out"].get("novelty_trend_p_value", float("nan"))
    wl_ = R["ab_out"].get("weekly_rel_lift", [])
    ld_ = s_["08_late_delivery_impact"].set_index(["tier", "first_delivery"]).repeat_rate_90d
    pr_ = s_["07_payment_risk"]; pr_ = pr_[pr_.tier.isna() & pr_.payment_method.notna()].set_index("payment_method")
    pre_ = pr_.drop(index="COD")
    pre_fail = (pre_.failed_order_rate * pre_.orders).sum() / pre_.orders.sum()
    cod_fail = pr_.loc["COD", "failed_order_rate"]
    gp_neg = int((R["elasticity"].gross_profit_change_10pct_off < 0).sum())
    T = {
        "tier": f"Tier-2/3 share of revenue: {t_share(y0):.0%} ({y0}) → {t_share(y1):.0%} ({y1}, Jan–Nov).",
        "fc_acc": f"{mnames[best_m]} has the lowest overall WAPE ({acc_all[best_m]:.1%}) vs "
                  + ", ".join(f"{mnames[k]} {v:.1%}" for k, v in acc_all.drop(best_m).items()) + ".",
        "season": "Full years 2024–2025. Peak month: " + " · ".join(f"{c.split(' ')[0]} {MON[m - 1]}" for c, (_, m) in pk.items()) + ".",
        "cohort": f"Average retention: M1 {mat_[1].mean():.0%} → M6 {mat_[6].mean():.0%} → M12 {mat_[12].mean():.0%}.",
        "ret_ch": f"Month-12 retention: best {m12.idxmax()} ({m12.max():.0%}), worst {m12.idxmin()} ({m12.min():.0%}).",
        "rfm": f"Champions: {seg_.loc['Champions', 'customer_share']:.0%} of customers, {seg_.loc['Champions', 'revenue_share']:.0%} of revenue.",
        "churn": f"Top drivers: {', '.join(imp_[:3])}" + (f"; a late last delivery ranks #{late_rank}." if late_rank else "."),
        "ab_daily": f"Cumulative lift read {dl_.iloc[6]:+.0%} after 7 days and {dl_.iloc[-1]:+.0%} at day 28 (weekly: "
                    + ", ".join(f"W{i + 1} {v:+.0%}" for i, v in enumerate(wl_)) + f"). Variant × week trend test p = {nov_p:.2f}: "
                    + ("no significant decay, so the early spike was noise. Don't stop tests early." if nov_p > .05
                       else "lift declines over time. Size the long-run effect on later weeks and confirm with a post-launch holdout."),
        "late": f"90-day repeat rate: {ld_[('All tiers', 'On time')]:.0%} after an on-time first delivery vs {ld_[('All tiers', 'Late')]:.0%} after a late one.",
        "payment": f"COD orders fail {cod_fail:.0%} of the time vs {pre_fail:.0%} for prepaid ({cod_fail / pre_fail:.1f}x).",
        "city_rank": "Score = 45% growth + 30% scale + 25% revenue per customer (winsorised z-scores).",
        "disc": ("Gross profit falls in every category: " if gp_neg == len(R["elasticity"])
                 else f"Gross profit falls in {gp_neg} of {len(R['elasticity'])} categories: ")
                + "demand is far less elastic than the break-even level.",
    }
    tabs = {
        "overview": ("Overview", [
            _card("Monthly net revenue & gross margin", "Festive Oct–Nov peaks every year; margin dips during deep-discount events.", _plot("rev_trend"), wide=True),
            _card("Net revenue by category (Jan–Nov)", "Electronics drives revenue; Fashion & Beauty drive margin.", _plot("cat_year")),
            _card("Revenue share by city tier", T["tier"], _plot("tier_share")),
        ], findings("Growth", "Profitability", "Markets")),
        "demand": ("Demand & Forecast", [
            _card("Weekly demand: back-test and 13-week forecast", "Use the selector to inspect any category. Shaded band = P10–P90.", _plot("forecast"), wide=True),
            _card("Forecast accuracy by model (26-week back-test)", T["fc_acc"], _plot("fc_acc")),
            _card("Seasonality index (units, 1.0 = average month)", T["season"], _plot("season")),
            _card("Inventory plan — next 13 weeks (95% service level, 2-week lead time)", "Safety stock sized from back-test forecast error.",
                  _table(inv, {"next13w_units": lambda v: f"{v:,.0f}", "avg_weekly": lambda v: f"{v:,.0f}",
                               "safety_stock": lambda v: f"{v:,.0f}", "reorder_point": lambda v: f"{v:,.0f}"}), wide=True),
        ], findings("Demand forecast")),
        "customers": ("Customers", [
            _card("Cohort retention (share of first-order cohort active in month N)", T["cohort"], _plot("cohort"), wide=True),
            _card("Retention by acquisition channel", T["ret_ch"], _plot("ret_ch")),
            _card("12-month LTV : CAC by channel", "Dashed line = 3x rule of thumb.", _plot("ltv_cac")),
            _card("RFM segments", T["rfm"], _plot("rfm")),
            _card("RFM playbook", "Recommended action per segment.", _table(seg, {"revenue_share": p1})),
            _card(f"Churn model ({R['churn']['summary']['best_model']}, out-of-time test)", T["churn"], _plot("churn"), wide=True),
            _card("Highest value-at-risk customers (scored 01-Dec-2026)", "Full list in outputs/tables/churn_scored_customers.csv.",
                  _table(risk, {"churn_probability": p1, "value_at_risk": inr}), wide=True),
        ], findings("Customers", "Acquisition", "Churn model")),
        "pricing": ("Pricing & Promotions", [
            _card("Sale events: GMV uplift vs margin (each dot = one event-year)", "Events below the dotted line sell at a gross loss. Hover for event & year.", _plot("events"), wide=True),
            _card("Price elasticity by category", "Log-log model with traffic & seasonality controls; × = simulator ground truth.", _plot("elasticity")),
            _card("What an extra 10% discount does", T["disc"],
                  _table(disc, {"elasticity": lambda v: f"{v:.2f}", "units_uplift": lambda v: f"{v:+.1%}",
                                "gross_profit_change": lambda v: f"{v:+.1%}", "breakeven_elasticity": lambda v: f"{v:.1f}"})),
            _card("Market-basket rules (sub-category)", "Bundle and recommend the high-lift pairs.",
                  _table(rules, {"support": lambda v: f"{v:.2%}", "confidence": p1, "lift": lambda v: f"{v:.2f}"}), wide=True),
        ], findings("Promotions", "Cross-sell")),
        "experiment": ("Experiment", [
            _card("Checkout redesign — conversion by device", "* = significant at 5%. Effect is concentrated on mobile.", _plot("ab")),
            _card("Cumulative lift over the 4-week test", T["ab_daily"], _plot("ab_daily")),
            _card("A/B test readout", "Two-proportion z-test, Newcombe CI, bootstrap revenue-per-session CI, MDE at 80% power.",
                  _table(abt, {"control CR": lambda v: f"{v:.2%}", "treatment CR": lambda v: f"{v:.2%}",
                               "relative lift": lambda v: f"{v:+.1%}", "p-value": lambda v: f"{v:.4f}",
                               "revenue/session Δ": lambda v: f"{'+' if v >= 0 else '−'}₹{abs(v):.2f}",
                               "MDE @ 80% power": lambda v: f"{v:.2f} pp"}), wide=True),
        ], findings("Experiment")),
        "markets": ("Markets & Ops", [
            _card("City market map", "Bubble = customers, colour = late-delivery rate. Hover for the recommendation.", _plot("city"), wide=True),
            _card("Late first delivery vs repeat purchase", T["late"], _plot("late")),
            _card("Order failure by payment method", T["payment"], _plot("payment")),
            _card("City opportunity ranking", T["city_rank"],
                  _table(city, {"ltm_revenue": inr, "yoy_growth": p1, "late_rate": p1, "cod_share": p1}, 24), wide=True),
        ], findings("Operations", "Markets")),
    }
    nav = "".join(f"<button data-tab='{t}' class='{'on' if i == 0 else ''}'>{v[0]}</button>" for i, (t, v) in enumerate(tabs.items()))
    panels = "".join(f"<div class='panel{' on' if i == 0 else ''}' id='p-{t}'><div class='grid'>{''.join(v[1])}</div>{v[2]}</div>"
                     for i, (t, v) in enumerate(tabs.items()))
    figjson = "{" + ",".join(f"{json.dumps(pid)}:{fig.to_json()}" for pid, fig in F.items()) + "}"
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{COMPANY} · Market Demand & Customer Intelligence</title>
<style>
:root{{--bg:#f6f5f1;--card:#fff;--ink:{INK};--muted:{MUTED};--line:{LINE};--acc:{ACC};--warn:{WARN}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 "IBM Plex Sans","Segoe UI",sans-serif}}
.top{{padding:22px 32px 14px;display:flex;justify-content:space-between;align-items:flex-end;gap:24px;flex-wrap:wrap;border-bottom:1px solid var(--line)}}
.top h1{{margin:0;font-size:21px;letter-spacing:-.01em}} .top h1 small{{color:var(--acc);font-weight:600;margin-right:10px}}
.top p{{margin:4px 0 0;color:var(--muted);font-size:12.5px}} .stamp{{font-size:12px;color:var(--muted);text-align:right}}
.kpis{{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));border-bottom:1px solid var(--line);background:var(--card)}}
.kpi{{padding:12px 16px;border-right:1px solid var(--line);display:flex;flex-direction:column;gap:2px}} .kpi:last-child{{border-right:0}}
.kpi span{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}}
.kpi strong{{font-size:19px;font-variant-numeric:tabular-nums}} .kpi em{{font-style:normal;font-size:12px;color:var(--muted)}}
nav{{display:flex;gap:2px;padding:0 24px;background:var(--bg);position:sticky;top:0;z-index:5;border-bottom:1px solid var(--line)}}
nav button{{font:inherit;border:0;background:none;padding:13px 14px 11px;color:var(--muted);cursor:pointer;border-bottom:2px solid transparent;min-height:44px}}
nav button:hover{{color:var(--ink)}} nav button.on{{color:var(--ink);border-bottom-color:var(--acc);font-weight:600}}
nav button:focus-visible{{outline:2px solid var(--acc);outline-offset:-2px}}
.panel{{display:none;padding:20px 24px 40px;grid-template-columns:minmax(0,1fr) 320px;gap:20px;align-items:start}} .panel.on{{display:grid}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:14px 16px 8px;min-width:0}} .card.wide{{grid-column:1/-1}}
.card header h3{{margin:0;font-size:14px}} .card header p{{margin:2px 0 6px;color:var(--muted);font-size:12.5px}}
.findings{{position:sticky;top:64px;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:14px 16px}}
.findings h3{{margin:0 0 8px;font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}}
.findings ol{{margin:0;padding-left:18px}} .findings li{{margin-bottom:14px}} .findings li b{{display:block;font-size:13px}}
.findings li span{{display:block;color:var(--muted);font-size:12.5px;margin-top:3px}} .findings li i{{display:block;font-style:normal;color:var(--acc);font-size:12.5px;margin-top:4px}}
.tbl{{overflow:auto;max-height:440px;margin-bottom:8px}} table{{border-collapse:collapse;width:100%;font-size:12.5px}}
th{{text-align:left;color:var(--muted);font-weight:600;text-transform:capitalize;border-bottom:1px solid var(--line);padding:6px 8px;position:sticky;top:0;background:#fff}}
td{{padding:6px 8px;border-bottom:1px solid #f0eee8}} td.num{{text-align:right;font-variant-numeric:tabular-nums}}
footer{{padding:0 24px 30px;color:var(--muted);font-size:12px}}
@media (max-width:1200px){{.kpis{{grid-template-columns:repeat(4,1fr)}} .panel.on{{grid-template-columns:1fr}} .findings{{position:static}}}}
@media (max-width:760px){{.kpis{{grid-template-columns:repeat(2,1fr)}} .grid{{grid-template-columns:1fr}} nav{{overflow-x:auto}}}}
</style>{plotly_js}</head><body>
<div class="top"><div><h1><small>{COMPANY}</small>Market Demand &amp; Customer Intelligence</h1>
<p>Omnichannel retail · 24 Indian cities · 7 categories · data Jan 2023 – Nov 2026 (synthetic, generated with known ground truth)</p></div>
<div class="stamp">Data as of 30 Nov 2026<br>Forecast horizon: 13 weeks</div></div>
<div class="kpis">{strip}</div><nav>{nav}</nav>{panels}
<footer>Built with Python · DuckDB SQL · scikit-learn · statsmodels · Plotly. Source: run_pipeline.py</footer>
<script>
const FIGS={figjson};
function render(tab){{document.querySelectorAll('#p-'+tab+' .plot').forEach(el=>{{
  if(!el.dataset.done){{const f=FIGS[el.id];Plotly.newPlot(el,f.data,f.layout,{{displaylogo:false,responsive:true}});el.dataset.done=1;}}
  else Plotly.Plots.resize(el);}});}}
function activate(tab){{
  if(!document.getElementById('p-'+tab)) tab='overview';
  document.querySelectorAll('nav button,.panel').forEach(x=>x.classList.remove('on'));
  document.querySelector('nav button[data-tab="'+tab+'"]').classList.add('on');
  document.getElementById('p-'+tab).classList.add('on');render(tab);
  if(location.hash.slice(1)!==tab) history.replaceState(null,'','#'+tab);}}
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>activate(b.dataset.tab)));
activate(location.hash.slice(1)||'overview');
</script></body></html>"""
    path.write_text(doc, encoding="utf-8")
    (DOCS / "index.html").write_text(doc, encoding="utf-8")      # served by GitHub Pages
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    return path
