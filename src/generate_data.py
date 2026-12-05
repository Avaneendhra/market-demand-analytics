"""Synthetic-but-realistic data generator for UrbanKart, a fictional Indian omnichannel retailer.

Produces 8 raw "source system" extracts (CSV) with *embedded business truths* that the
analysis must rediscover, plus deliberate real-world dirt that the cleaning step must fix:

  truths : festive/Diwali seasonality, category price elasticities, AC/cooler summer peaks,
           tier-2/3 city growth, late deliveries -> higher churn, COD -> cancellations/returns,
           channel-specific CAC & retention, product complementarity (baskets), A/B test effect
           that differs by device.
  dirt   : duplicate rows, mixed date formats, inconsistent city/category/gender/payment labels,
           missing ages & costs, negative quantities, 100x price typos.
"""
import numpy as np
import pandas as pd

from .config import RAW, SAMPLE, SEED, START_DATE, END_DATE, CATEGORIES, TRUE_ELASTICITY

CITIES = [  # city, state, region, tier, weight, lat, lon
    ("Mumbai", "Maharashtra", "West", 1, 10, 19.08, 72.88), ("Delhi", "Delhi", "North", 1, 10, 28.70, 77.10),
    ("Bengaluru", "Karnataka", "South", 1, 9, 12.97, 77.59), ("Hyderabad", "Telangana", "South", 1, 7, 17.39, 78.49),
    ("Chennai", "Tamil Nadu", "South", 1, 6, 13.08, 80.27), ("Kolkata", "West Bengal", "East", 1, 6, 22.57, 88.36),
    ("Pune", "Maharashtra", "West", 1, 5, 18.52, 73.86), ("Ahmedabad", "Gujarat", "West", 1, 4, 23.02, 72.57),
    ("Jaipur", "Rajasthan", "North", 2, 4, 26.91, 75.79), ("Lucknow", "Uttar Pradesh", "North", 2, 4, 26.85, 80.95),
    ("Chandigarh", "Chandigarh", "North", 2, 2, 30.73, 76.78), ("Indore", "Madhya Pradesh", "Central", 2, 3, 22.72, 75.86),
    ("Kochi", "Kerala", "South", 2, 3, 9.93, 76.27), ("Coimbatore", "Tamil Nadu", "South", 2, 3, 11.02, 76.96),
    ("Nagpur", "Maharashtra", "Central", 2, 2, 21.15, 79.09), ("Surat", "Gujarat", "West", 2, 3, 21.17, 72.83),
    ("Bhubaneswar", "Odisha", "East", 2, 2, 20.30, 85.82), ("Dehradun", "Uttarakhand", "North", 3, 2, 30.32, 78.03),
    ("Ranchi", "Jharkhand", "East", 3, 2, 23.34, 85.31), ("Raipur", "Chhattisgarh", "Central", 3, 2, 21.25, 81.63),
    ("Mysuru", "Karnataka", "South", 3, 2, 12.30, 76.64), ("Varanasi", "Uttar Pradesh", "North", 3, 2, 25.32, 82.97),
    ("Guwahati", "Assam", "East", 3, 2, 26.14, 91.74), ("Udaipur", "Rajasthan", "North", 3, 1, 24.59, 73.71),
]
CITY_ALIASES = {"Mumbai": ["mumbai", "Bombay", "MUMBAI "], "Bengaluru": ["Bangalore", "bengaluru", "BLR"],
                "Delhi": ["New Delhi", "delhi ", "DELHI"], "Kolkata": ["Calcutta", "kolkata"],
                "Chennai": ["Madras", "chennai"], "Mysuru": ["Mysore"], "Varanasi": ["Banaras", "varanasi"]}

SUBCATS = {  # sub_category, min list price, max list price (INR)
    "Electronics": [("Smartphones", 8000, 60000), ("Laptops", 30000, 90000), ("Headphones", 800, 8000),
                    ("Smartwatches", 1500, 15000), ("Mobile Accessories", 199, 1999)],
    "Fashion": [("Men's Apparel", 399, 2999), ("Women's Apparel", 399, 3999), ("Footwear", 599, 4999),
                ("Ethnic Wear", 799, 6999), ("Winter Wear", 899, 4999)],
    "Home & Kitchen": [("Cookware", 499, 4999), ("Home Decor", 249, 3999), ("Furnishing", 399, 5999),
                       ("Storage", 199, 1999), ("Small Appliances", 999, 7999)],
    "Beauty & Personal Care": [("Skincare", 149, 1999), ("Haircare", 99, 999), ("Makeup", 149, 1499),
                               ("Fragrances", 299, 3999), ("Grooming", 199, 2999)],
    "Grocery & Gourmet": [("Staples", 49, 899), ("Snacks", 29, 399), ("Beverages", 49, 699),
                          ("Dry Fruits", 199, 1999), ("Sweets & Gifting", 199, 1499)],
    "Sports & Fitness": [("Fitness Equipment", 499, 14999), ("Sportswear", 399, 2999), ("Outdoor & Cycling", 999, 19999)],
    "Appliances": [("Air Conditioners", 26000, 55000), ("Air Coolers", 5000, 14000),
                   ("Refrigerators", 15000, 45000), ("Washing Machines", 14000, 38000)],
}
CAT_SHARE = {"Electronics": .15, "Fashion": .26, "Home & Kitchen": .14, "Beauty & Personal Care": .15,
             "Grocery & Gourmet": .18, "Sports & Fitness": .06, "Appliances": .06}
MARGIN = {"Electronics": (.08, .18), "Fashion": (.45, .60), "Home & Kitchen": (.32, .45),
          "Beauty & Personal Care": (.40, .55), "Grocery & Gourmet": (.12, .22),
          "Sports & Fitness": (.30, .42), "Appliances": (.12, .20)}
SUB_SEASON = {  # month multipliers Jan..Dec for sub-categories with strong seasonality
    "Air Conditioners": [.3, .4, .9, 2.2, 2.8, 2.0, .8, .5, .5, .7, .5, .3],
    "Air Coolers": [.2, .3, 1.0, 2.4, 2.8, 1.8, .6, .4, .4, .4, .3, .2],
    "Refrigerators": [.8, .9, 1.1, 1.4, 1.5, 1.3, 1.0, .9, 1.0, 1.3, 1.1, .8],
    "Winter Wear": [2.0, 1.0, .4, .2, .1, .1, .1, .2, .4, 1.0, 2.2, 2.6],
    "Ethnic Wear": [1.0, .9, 1.1, .9, 1.0, .8, .8, 1.1, 1.4, 2.0, 1.8, 1.2],
    "Sweets & Gifting": [.9, .8, 1.2, .8, .8, .8, .8, 1.2, 1.0, 2.4, 2.2, 1.0],
    "Dry Fruits": [1.1, .9, .9, .8, .8, .8, .8, .9, 1.0, 2.0, 1.8, 1.3],
    "Fitness Equipment": [1.9, 1.3, 1.1, 1.0, .9, .8, .8, .8, .8, .9, .9, 1.0],
    "Smartphones": [1.0, .9, .9, .9, .9, .9, 1.0, 1.1, 1.4, 1.7, 1.3, 1.0],
    "Laptops": [.9, .8, .9, 1.0, 1.1, 1.3, 1.3, 1.0, 1.0, 1.4, 1.2, .9],
    "Home Decor": [.9, .8, .9, .8, .8, .8, .8, .9, 1.1, 2.0, 1.6, 1.1],
    "Beverages": [.8, .9, 1.1, 1.4, 1.5, 1.2, 1.0, .9, .9, .9, .8, .8],
}
COMPLEMENTS = {"Smartphones": "Mobile Accessories", "Laptops": "Headphones", "Cookware": "Storage",
               "Skincare": "Makeup", "Fitness Equipment": "Sportswear", "Snacks": "Beverages",
               "Ethnic Wear": "Footwear", "Sweets & Gifting": "Dry Fruits", "Haircare": "Grooming"}
BRANDS = ["Aarav", "Zenith", "Kavya", "Nimbus", "Trident", "Saffron", "Orbit", "Lotus", "Vayu", "Indus",
          "Mira", "Kosmo", "Tara", "Rudra", "Sarvam", "Ekam"]

DIWALI = {2023: "2023-11-12", 2024: "2024-11-01", 2025: "2025-10-20", 2026: "2026-11-08", 2027: "2027-10-29"}
PLANNED_UNTIL = "2027-03-31"
HOLI = {2023: "2023-03-08", 2024: "2024-03-25", 2025: "2025-03-14", 2026: "2026-03-04", 2027: "2027-03-22"}

ACQ = ["Organic", "Paid Search", "Social Ads", "Affiliate", "Referral", "Influencer", "Offline Store"]
ACQ_P = np.array([.22, .22, .18, .12, .10, .06, .10])
ACQ_LAMBDA = np.array([1.15, 1.0, .85, .8, 1.25, .9, 1.1])     # purchase-frequency multiplier
ACQ_CHURN = np.array([.85, 1.0, 1.35, 1.3, .7, 1.2, .8])        # churn-propensity multiplier
TRUE_CAC = {"Paid Search": 420, "Social Ads": 260, "Affiliate": 340, "Influencer": 650, "Referral": 180}


def _choice_rows(rng, probs, labels):
    """Vectorised categorical draw where every row has its own probability vector."""
    probs = probs / probs.sum(axis=1, keepdims=True)
    cum = probs.cumsum(axis=1)
    u = rng.random((probs.shape[0], 1))
    idx = (u > cum).sum(axis=1).clip(0, len(labels) - 1)
    return np.asarray(labels)[idx]


def _events(dates):
    """Daily demand multiplier from sale events + category discount depth matrix."""
    D, cats = len(dates), CATEGORIES
    mult, disc, rows = np.ones(D), np.zeros((D, len(cats))), []
    ci = {c: i for i, c in enumerate(cats)}

    def add(name, start, end, m, discounts):
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        if not mask.any():
            return
        mult[mask] = np.maximum(mult[mask], m)
        for c, d in discounts.items():
            disc[mask, ci[c]] = np.maximum(disc[mask, ci[c]], d)
            rows.append((name, pd.Timestamp(start).date(), pd.Timestamp(end).date(), c, d))

    for y in range(dates.min().year, dates.max().year + 1):
        dw, hl = pd.Timestamp(DIWALI[y]), pd.Timestamp(HOLI[y])
        add("Republic Day Sale", f"{y}-01-19", f"{y}-01-26", 1.25, {"Electronics": .15, "Fashion": .25, "Appliances": .12})
        add("Holi Sale", hl - pd.Timedelta(days=6), hl, 1.10, {"Beauty & Personal Care": .15, "Grocery & Gourmet": .10, "Fashion": .15})
        add("Summer Sale", f"{y}-04-15", f"{y}-05-10", 1.10, {"Appliances": .18, "Home & Kitchen": .10})
        add("End of Season Sale", f"{y}-06-20", f"{y}-07-10", 1.15, {"Fashion": .40, "Sports & Fitness": .20})
        add("Independence Day Sale", f"{y}-08-08", f"{y}-08-15", 1.30,
            {"Electronics": .20, "Fashion": .30, "Home & Kitchen": .20, "Beauty & Personal Care": .15,
             "Grocery & Gourmet": .08, "Sports & Fitness": .20, "Appliances": .18})
        add("Big Festive Sale", dw - pd.Timedelta(days=28), dw - pd.Timedelta(days=20), 2.0,
            {"Electronics": .30, "Fashion": .40, "Home & Kitchen": .30, "Beauty & Personal Care": .20,
             "Grocery & Gourmet": .10, "Sports & Fitness": .25, "Appliances": .25})
        add("Diwali Week", dw - pd.Timedelta(days=7), dw + pd.Timedelta(days=1), 1.5,
            {"Grocery & Gourmet": .12, "Home & Kitchen": .20, "Fashion": .20, "Beauty & Personal Care": .15})
        add("Year End Sale", f"{y}-12-20", f"{y}-12-31", 1.15, {"Fashion": .30, "Electronics": .12})
    rng = np.random.default_rng(SEED + 7)          # weekly 3-day flash deals -> extra price variation
    for wk in pd.date_range(dates.min(), dates.max(), freq="W-WED"):
        c = cats[rng.integers(len(cats))]
        add("Flash Deal", wk, wk + pd.Timedelta(days=2), 1.0, {c: round(float(rng.uniform(.08, .30)), 2)})
    return mult, disc, pd.DataFrame(rows, columns=["event", "start_date", "end_date", "category", "discount_pct"])


def generate(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    D = len(dates)
    yrs = (np.arange(D) / 365.25)
    # promo calendar includes *planned* future events (needed as known covariates for forecasting)
    ev_mult, cat_disc, promo_cal = _events(pd.date_range(START_DATE, PLANNED_UNTIL, freq="D"))
    ev_mult, cat_disc = ev_mult[:D], cat_disc[:D]
    dow = np.array([.95, .92, .94, .98, 1.05, 1.12, 1.04])[dates.day_of_week]
    mon = np.array([.95, .90, .95, .97, 1.0, .95, .90, 1.0, 1.05, 1.15, 1.2, 1.1])[dates.month - 1]
    s = dow * mon * ev_mult
    smax = s.max()

    # ---------------- cities ----------------
    cities = pd.DataFrame(CITIES, columns=["city", "state", "region", "tier", "weight", "lat", "lon"])
    cities["has_store"] = cities["tier"] <= 2

    # ---------------- customers ----------------
    signups = rng.poisson(17 * np.exp(.28 * yrs) * (.6 + .4 * s / s.mean()))
    sday = np.repeat(np.arange(D), signups)
    N = len(sday)
    y_c = sday / 365.25
    p_t1, p_t3 = .62 - .05 * y_c, .10 + .035 * y_c
    tier = _choice_rows(rng, np.c_[p_t1, 1 - p_t1 - p_t3, p_t3], [1, 2, 3])
    city = np.empty(N, dtype=object)
    for t in (1, 2, 3):
        sub = cities[cities.tier == t]
        m = tier == t
        city[m] = rng.choice(sub.city.values, size=m.sum(), p=(sub.weight / sub.weight.sum()).values)
    acq_p = np.tile(ACQ_P, (N, 1))
    acq_p[:, 2] *= 1 + .15 * y_c                     # social ads share grows
    acq_p[:, 5] *= 1 + .30 * y_c                     # influencer share grows
    acq_p[tier == 3, 6] = 0                          # no stores in tier-3
    acq = _choice_rows(rng, acq_p, ACQ)
    ai = pd.Series(acq).map({a: i for i, a in enumerate(ACQ)}).values
    loyalty = rng.random(N) < np.where(np.isin(acq, ["Organic", "Referral"]), .32, .18)
    lam = rng.gamma(1.3, .45, N) * ACQ_LAMBDA[ai] * np.where(loyalty, 1.5, 1) * pd.Series(tier).map({1: 1.08, 2: 1.0, 3: .92}).values
    lam = lam.clip(.04, 6)
    pchurn = (rng.beta(2, 11, N) * ACQ_CHURN[ai] * np.where(loyalty, .6, 1)).clip(.01, .8)
    fav = rng.choice(CATEGORIES, size=N, p=np.array(list(CAT_SHARE.values())) / sum(CAT_SHARE.values()))
    gender = rng.choice(["Male", "Female", "Other"], size=N, p=[.52, .46, .02])
    age = rng.normal(31, 8, N).clip(18, 65).round()
    cust = pd.DataFrame({"customer_id": [f"C{i:06d}" for i in range(1, N + 1)], "signup_date": dates[sday],
                         "city": city, "gender": gender, "age": age, "acquisition_channel": acq,
                         "loyalty_member": loyalty})

    # ---------------- order process (Poisson thinning + experience-driven churn) ----------------
    tier_arr = np.asarray(tier)
    never = rng.random(N) < .12                    # registered but never purchased
    t = sday + rng.exponential(1.5, N)
    first = np.ones(N, bool)
    active = ~never
    rate = lam * smax / 30.0
    rec = {k: [] for k in ["c", "d", "ch", "pay", "status", "promised", "ddays", "late"]}
    promised_by_tier = np.array([0, 3, 4, 5])
    base_by_tier, sd_by_tier = np.array([0, 1.9, 2.9, 4.2]), np.array([0, .9, 1.1, 1.4])
    while True:
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        tt = t[idx]
        over = tt >= D
        active[idx[over]] = False
        idx, tt = idx[~over], tt[~over]
        if idx.size == 0:
            break
        d = tt.astype(int)
        acc = first[idx] | (rng.random(idx.size) < s[d] / smax)
        o, od = idx[acc], d[acc]
        if o.size:
            n, ot, oy = o.size, tier_arr[o], od / 365.25
            store_ok = (ot <= 2)
            p_store = np.where(acq[o] == "Offline Store", .65, .08) * store_ok
            p_app = (1 - p_store) * (.38 + .06 * oy)
            ch = _choice_rows(rng, np.c_[p_store, p_app, 1 - p_store - p_app], ["Store", "App", "Web"])
            cod = np.select([ot == 1, ot == 2], [.12, .22], .34) - .02 * oy
            upi = .40 + .06 * oy
            online_p = np.c_[upi, np.full(n, .13), np.full(n, .08), cod, np.full(n, .06), 1 - upi - .27 - cod]
            pay = _choice_rows(rng, online_p.clip(.01), ["UPI", "Credit Card", "Debit Card", "COD", "Net Banking", "Wallet"])
            pay = np.where(ch == "Store", rng.choice(["UPI", "Credit Card", "Debit Card", "Cash"], n, p=[.55, .2, .15, .1]), pay)
            cancel = (ch != "Store") & (rng.random(n) < np.where(pay == "COD", .10, .025))
            festive = np.isin(dates[od].month, [10, 11])
            dd = np.maximum(1, np.round(rng.normal(base_by_tier[ot] + .8 * festive, sd_by_tier[ot])))
            prom = promised_by_tier[ot]
            online_ok = (ch != "Store") & ~cancel
            late = online_ok & (dd > prom)
            for k, v in zip(rec, [o, od, ch, pay, np.where(cancel, "Cancelled", "Completed"),
                                  np.where(ch == "Store", np.nan, prom), np.where(online_ok, dd, np.nan), late]):
                rec[k].append(v)
            pe = pchurn[o] + late * (.10 + .08 * first[o]) + cancel * .08
            active[o[rng.random(n) < pe]] = False
            first[o] = False
        t[idx] = tt + rng.exponential(1.0, idx.size) / rate[idx]
    R = {k: np.concatenate(v) for k, v in rec.items()}
    nO = len(R["c"])
    hour = np.where(R["ch"] == "App", rng.choice(24, nO, p=_hours("app")),
                    np.where(R["ch"] == "Web", rng.choice(24, nO, p=_hours("web")), rng.choice(24, nO, p=_hours("store"))))
    ts = dates[R["d"]] + pd.to_timedelta(hour, "h") + pd.to_timedelta(rng.integers(0, 3600, nO), "s")
    orders = pd.DataFrame({"customer_idx": R["c"], "day": R["d"], "order_ts": ts, "channel": R["ch"],
                           "payment_method": R["pay"], "order_status": R["status"],
                           "promised_days": R["promised"], "delivery_days": R["ddays"]})
    orders = orders.sort_values("order_ts").reset_index(drop=True)
    orders["order_id"] = [f"UK{i:07d}" for i in range(1, nO + 1)]
    orders["customer_id"] = cust.customer_id.values[orders.customer_idx]

    # ---------------- order lines ----------------
    sub_rows = [(c, sname, lo, hi) for c in CATEGORIES for sname, lo, hi in SUBCATS[c]]
    subs = pd.DataFrame(sub_rows, columns=["category", "sub_category", "lo", "hi"])
    subs["cat_idx"] = subs.category.map({c: i for i, c in enumerate(CATEGORIES)})
    n_in_cat = subs.groupby("category").sub_category.transform("count")
    subs["share"] = subs.category.map(CAT_SHARE) / n_in_cat
    season = np.array([SUB_SEASON.get(sn, [1] * 12) for sn in subs.sub_category]).T          # 12 x S
    elas = np.array([TRUE_ELASTICITY[c] for c in subs.category])
    nl = 1 + rng.poisson(np.where(orders.channel == "Store", .9, .45))
    L = pd.DataFrame({"oi": np.repeat(np.arange(nO), nl)})
    L_day = orders.day.values[L.oi]
    L_fav = pd.Series(fav[orders.customer_idx.values[L.oi]]).map({c: i for i, c in enumerate(CATEGORIES)}).values
    chosen = np.empty(len(L), dtype=int)
    for a in range(0, len(L), 60000):
        sl = slice(a, a + 60000)
        dd_, mm = L_day[sl], dates[L_day[sl]].month.values - 1
        disc_s = cat_disc[dd_][:, subs.cat_idx.values]                    # n x S
        w = subs.share.values * season[mm] * (1 - disc_s) ** elas
        w = w * np.where(subs.cat_idx.values[None, :] == L_fav[sl][:, None], 2.2, 1.0)
        chosen[sl] = _choice_rows(rng, w, np.arange(len(subs)))
    L["sub_idx"] = chosen
    comp_map = {subs.index[subs.sub_category == a][0]: subs.index[subs.sub_category == b][0] for a, b in COMPLEMENTS.items()}
    has_comp = L.sub_idx.isin(list(comp_map)) & (rng.random(len(L)) < .30)
    extra = pd.DataFrame({"oi": L.oi[has_comp].values, "sub_idx": L.sub_idx[has_comp].map(comp_map).values})
    L = pd.concat([L, extra], ignore_index=True).sort_values("oi", kind="stable").reset_index(drop=True)

    # products catalogue + product pick (Zipf popularity within sub-category)
    prods, pick = [], np.empty(len(L), dtype=object)
    pid = 1
    for si, r in subs.iterrows():
        k = int(rng.integers(9, 15))
        lo_m, hi_m = MARGIN[r.category]
        ids = [f"P{pid + j:04d}" for j in range(k)]
        pid += k
        price = np.round(np.exp(rng.uniform(np.log(r.lo), np.log(r.hi), k)), -1) - 1
        margin = rng.uniform(lo_m, hi_m, k)
        for j in range(k):
            prods.append((ids[j], f"{rng.choice(BRANDS)} {r.sub_category} {chr(65 + j)}{rng.integers(10, 99)}",
                          r.category, r.sub_category, rng.choice(BRANDS), price[j], round(price[j] * (1 - margin[j]), 2),
                          pd.Timestamp("2021-06-01") + pd.Timedelta(days=int(rng.integers(0, 600)))))
        m = (L.sub_idx == si).values
        pw = 1 / np.arange(1, k + 1) ** 1.1
        pick[m] = rng.choice(ids, size=m.sum(), p=pw / pw.sum())
    products = pd.DataFrame(prods, columns=["product_id", "product_name", "category", "sub_category", "brand",
                                            "list_price", "unit_cost", "launch_date"])
    L["product_id"] = pick
    L = L.merge(products[["product_id", "category", "list_price"]], on="product_id", how="left")
    lday = orders.day.values[L.oi]
    ci = L.category.map({c: i for i, c in enumerate(CATEGORIES)}).values
    disc = (cat_disc[lday, ci] + rng.uniform(0, .06, len(L))).clip(0, .7).round(2)
    L["discount_pct"] = disc
    L["unit_price"] = np.round(L.list_price * (1 - disc), 0)
    lam_q = L.category.map({"Grocery & Gourmet": 1.0, "Beauty & Personal Care": .35, "Fashion": .15}).fillna(.03).values
    L["quantity"] = 1 + rng.poisson(lam_q)
    L["order_id"] = orders.order_id.values[L.oi]
    L["line_no"] = L.groupby("oi").cumcount() + 1

    # returns (order-level) driven by category mix and COD
    has_fashion, has_elec = np.zeros(nO, bool), np.zeros(nO, bool)
    has_fashion[L.oi[L.category == "Fashion"].values] = True
    has_elec[L.oi[L.category == "Electronics"].values] = True
    p_ret = np.where(has_fashion, .13, np.where(has_elec, .05, .03)) + np.where(orders.payment_method == "COD", .04, 0)
    p_ret = np.where(orders.channel == "Store", .02, p_ret)
    ret = (orders.order_status == "Completed") & (rng.random(nO) < p_ret)
    orders.loc[ret, "order_status"] = "Returned"
    gross = (L.unit_price * L.quantity).groupby(L.oi).sum().reindex(range(nO), fill_value=0).values
    orders["shipping_fee"] = np.where((orders.channel != "Store") & (gross < 499), 49, 0)

    # ---------------- marketing spend (drives CAC analysis) ----------------
    acq_daily = pd.crosstab(sday, acq).reindex(range(D), fill_value=0)
    mk = []
    cpm = {"Paid Search": 180, "Social Ads": 90, "Affiliate": 120, "Influencer": 150}
    ctr = {"Paid Search": .035, "Social Ads": .011, "Affiliate": .02, "Influencer": .009}
    for chn, cac in TRUE_CAC.items():
        spend = (acq_daily[chn].values * cac * rng.lognormal(0, .25, D) + 1500 * s).round(0)
        imp = np.where(chn == "Referral", np.nan, (spend / cpm.get(chn, 1) * 1000).round())
        clk = np.where(chn == "Referral", np.nan, (imp * ctr.get(chn, 0) * rng.lognormal(0, .1, D)).round())
        mk.append(pd.DataFrame({"date": dates, "channel": chn, "spend_inr": spend, "impressions": imp, "clicks": clk}))
    marketing = pd.concat(mk, ignore_index=True)

    ab = _ab_test(rng)
    return {"cities": cities.drop(columns="weight"), "customers": cust, "products": products,
            "orders": orders[["order_id", "customer_id", "order_ts", "channel", "payment_method", "order_status",
                              "promised_days", "delivery_days", "shipping_fee"]],
            "order_items": L[["order_id", "line_no", "product_id", "quantity", "list_price", "unit_price", "discount_pct"]],
            "marketing_spend": marketing, "promo_calendar": promo_cal, "ab_test_sessions": ab}


def _hours(kind):
    h = np.arange(24)
    if kind == "app":
        p = .2 + np.exp(-((h - 21) ** 2) / 8) * 3 + np.exp(-((h - 13) ** 2) / 6)
    elif kind == "web":
        p = .2 + np.exp(-((h - 15) ** 2) / 12) * 2 + np.exp(-((h - 11) ** 2) / 6)
    else:
        p = np.where((h >= 10) & (h <= 21), 1 + np.exp(-((h - 19) ** 2) / 6) * 2, 0.0)
    return p / p.sum()


def _ab_test(rng):
    """Checkout-redesign experiment, 4 weeks in Aug 2026. Helps mobile, slightly hurts desktop."""
    n = 140_000
    start = pd.Timestamp("2026-08-03")
    variant = np.where(rng.random(n) < .5, "control", "treatment")
    device = rng.choice(["mobile", "desktop"], n, p=[.7, .3])
    source = rng.choice(["organic", "paid", "social", "email", "direct"], n, p=[.3, .25, .2, .1, .15])
    visitor = rng.choice(["new", "returning"], n, p=[.55, .45])
    p_chk = np.where(device == "mobile", .14, .17) * np.where(visitor == "returning", 1.25, .85)
    reached = rng.random(n) < p_chk
    base = np.where(device == "mobile", .22, .28)
    lift = np.where(variant == "treatment", np.where(device == "mobile", 1.15, .97), 1.0)
    purchased = reached & (rng.random(n) < base * lift)
    revenue = np.where(purchased, rng.lognormal(np.log(1500), .6, n).round(0), 0.0)
    ts = start + pd.to_timedelta(rng.integers(0, 28 * 86400, n), "s")
    return pd.DataFrame({"session_id": [f"S{i:07d}" for i in range(1, n + 1)],
                         "user_id": [f"V{x:06d}" for x in rng.integers(1, 95_000, n)],
                         "session_start": ts, "variant": variant, "device": device, "traffic_source": source,
                         "visitor_type": visitor, "reached_checkout": reached.astype(int),
                         "purchased": purchased.astype(int), "revenue_inr": revenue}).sort_values("session_start")


def _dirty(tables: dict, seed: int = SEED) -> dict:
    """Inject realistic data-quality issues so the cleaning layer has real work to do."""
    rng = np.random.default_rng(seed + 1)
    c = tables["customers"].copy()
    c["signup_date"] = c.signup_date.dt.strftime("%Y-%m-%d")
    m = rng.random(len(c)) < .15
    c.loc[m, "signup_date"] = pd.to_datetime(c.loc[m, "signup_date"]).dt.strftime("%d/%m/%Y")
    for canon, aliases in CITY_ALIASES.items():
        idx = c.index[(c.city == canon) & (rng.random(len(c)) < .25)]
        c.loc[idx, "city"] = rng.choice(aliases, len(idx))
    c["gender"] = c.gender.astype(object)
    gm = rng.random(len(c)) < .2
    c.loc[gm, "gender"] = c.loc[gm, "gender"].map({"Male": "M", "Female": "F", "Other": "other"})
    c.loc[rng.random(len(c)) < .04, "age"] = np.nan
    c["loyalty_member"] = np.where(c.loyalty_member, rng.choice(["Y", "Yes", "1"], len(c)), rng.choice(["N", "No", "0"], len(c)))
    c = pd.concat([c, c.sample(frac=.015, random_state=seed)]).sample(frac=1, random_state=seed)

    p = tables["products"].copy()
    pm = rng.random(len(p)) < .15
    p.loc[pm, "category"] = p.loc[pm, "category"].str.upper()
    p.loc[rng.random(len(p)) < .03, "unit_cost"] = np.nan

    o = tables["orders"].copy()
    o["order_ts"] = o.order_ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    pmx = rng.random(len(o)) < .05
    o.loc[pmx, "payment_method"] = o.loc[pmx, "payment_method"].map(
        {"UPI": "upi", "COD": "Cash on Delivery", "Credit Card": "credit_card", "Debit Card": "DEBIT CARD",
         "Net Banking": "netbanking", "Wallet": "wallet", "Cash": "cash"})
    o = pd.concat([o, o.sample(frac=.005, random_state=seed)])

    it = tables["order_items"].copy()
    neg = rng.random(len(it)) < .003
    it.loc[neg, "quantity"] = -it.loc[neg, "quantity"]
    typo = rng.random(len(it)) < .001
    it.loc[typo, "unit_price"] = it.loc[typo, "unit_price"] * 100
    it = pd.concat([it, it.sample(frac=.002, random_state=seed)])
    return {**tables, "customers": c, "products": p, "orders": o, "order_items": it}


def main():
    tables = _dirty(generate())
    for name, df in tables.items():
        df.to_csv(RAW / f"{name}.csv", index=False)
        df.head(200).to_csv(SAMPLE / f"{name}.csv", index=False)   # small, committed to git
        print(f"  raw/{name}.csv  rows={len(df):,}")


if __name__ == "__main__":
    main()
