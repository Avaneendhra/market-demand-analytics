"""DuckDB warehouse: load staging tables, build the star schema, export it for Power BI/Tableau,
and run every analytical SQL file in /sql, saving each result set to outputs/sql_results/."""
import duckdb
import pandas as pd

from .config import PROCESSED, DB_PATH, SQL_DIR, SQL_OUT, POWERBI

STAGING = ["cities", "customers", "products", "orders", "order_items", "marketing_spend",
           "promo_calendar", "ab_test_sessions"]
STAR = ["dim_date", "dim_city", "dim_product", "dim_customer", "fact_orders", "fact_sales"]


def connect(read_only: bool = False):
    # single thread => fixed aggregation order => bit-identical float results on every run (data is small)
    return duckdb.connect(str(DB_PATH), read_only=read_only, config={"threads": 1})


def build() -> dict:
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = connect()
    for t in STAGING:
        con.execute(f"CREATE TABLE stg_{t} AS SELECT * FROM read_parquet('{(PROCESSED / f'{t}.parquet').as_posix()}')")
    con.execute((SQL_DIR / "00_star_schema.sql").read_text(encoding="utf-8"))

    for t in STAR:                                       # Power BI / Tableau ready extracts
        con.execute(f"COPY {t} TO '{(POWERBI / f'{t}.csv').as_posix()}' (HEADER, DELIMITER ',')")

    results = {}
    for f in sorted(SQL_DIR.glob("[0-9][0-9]_*.sql")):
        if f.name.startswith("00_"):
            continue
        try:
            df = con.execute(f.read_text(encoding="utf-8")).df()
        except duckdb.Error as e:
            raise RuntimeError(f"SQL failed in {f.name}: {e}") from e
        df.to_csv(SQL_OUT / f"{f.stem}.csv", index=False)
        results[f.stem] = df
    counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in STAR}
    con.close()
    return {"results": results, "row_counts": counts}


if __name__ == "__main__":
    out = build()
    print(out["row_counts"])
    for k, v in out["results"].items():
        print(f"\n== {k} ({len(v)} rows)\n{v.head(8).to_string()}")
