"""One-command end-to-end pipeline:  python run_pipeline.py  [--skip-generate]

raw data -> cleaning & DQ -> DuckDB star schema + SQL analytics -> Python analytics & ML
         -> charts, interactive dashboard, executive summary, Excel workbook.
"""
import argparse
import json
import sys
import time

import pandas as pd

from src import analysis as A
from src import charts, dashboard, ml, report
from src.clean import clean
from src.config import OUT, RAW
from src.generate_data import main as generate
from src.warehouse import build, connect

if hasattr(sys.stdout, "reconfigure"):            # Windows consoles/pipes default to cp1252
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def step(name):
    def deco(fn):
        def run(*a, **kw):
            t = time.perf_counter()
            print(f"▶ {name} ...", flush=True)
            out = fn(*a, **kw)
            print(f"  ✓ {name} ({time.perf_counter() - t:.1f}s)", flush=True)
            return out
        return run
    return deco


def main(skip_generate: bool = False):
    t0 = time.perf_counter()
    if not skip_generate or not (RAW / "orders.csv").exists():
        step("1/7 Generate raw source extracts")(generate)()
    dq = step("2/7 Clean, validate & log data quality")(clean)()
    wh = step("3/7 Build DuckDB star schema + run SQL analytics")(build)()
    con = connect(read_only=True)
    R = {"dq": dq, "sql": wh["results"]}

    @step("4/7 Customer, pricing, experiment & market analytics")
    def analytics():
        R["kpis"] = A.headline_kpis(con)
        _, R["rfm_seg"] = A.rfm_segments(wh["results"]["06_rfm_scores"])
        R["cohort_mat"], R["ret_by_ch"] = A.cohort_views(wh["results"]["03_cohort_retention"], con)
        R["basket"] = A.market_basket(con)
        R["elasticity"], _ = A.price_elasticity(con)
        R["ab_res"], R["ab_out"], R["ab_daily"] = A.ab_test(con)
        R["city"] = A.city_opportunity(con)

    @step("5/7 Machine learning: demand forecasting + churn model")
    def models():
        R["fc_units"] = ml.forecast(con, "units")
        R["fc_gmv"] = ml.forecast(con, "gmv")
        R["weekly"] = R["fc_units"]["history"].rename(columns={"actual": "units"})
        R["churn"] = ml.churn_model(con)

    @step("6/7 Charts + interactive dashboard")
    def visuals():
        R["figures"] = charts.build_all(R)
        R["dashboard"] = dashboard.build(R)

    @step("7/7 Executive summary + Excel workbook")
    def reports():
        R["summary_md"] = report.executive_summary(R)
        R["excel"] = report.excel_workbook(R)

    analytics(); models(); visuals(); reports()
    con.close()

    summary = {"row_counts": wh["row_counts"], "kpis": R["kpis"],
               "forecast_wape_units": R["fc_units"]["accuracy"].query("category == 'ALL CATEGORIES'")
                                       .set_index("model").wape.to_dict(),
               "churn": R["churn"]["summary"] | {"roc_auc": float(R["churn"]["metrics"].roc_auc.max())},
               "ab_test": {k: (v if not hasattr(v, "item") else v.item()) for k, v in R["ab_out"].items()},
               "insights": report.insights(R), "runtime_seconds": round(time.perf_counter() - t0, 1)}
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nDone in {summary['runtime_seconds']}s")
    print(f"  Dashboard : {R['dashboard']}\n  Summary   : {R['summary_md']}\n  Excel     : {R['excel']}")
    for x in summary["insights"]:
        print(f"  • [{x['area']}] {x['headline']}")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-generate", action="store_true", help="reuse existing raw CSVs")
    main(ap.parse_args().skip_generate)
