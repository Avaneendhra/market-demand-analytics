"""Central configuration: paths, simulation window, seeds and business constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
WAREHOUSE = DATA / "warehouse"
POWERBI = WAREHOUSE / "powerbi_star_schema"
DB_PATH = WAREHOUSE / "urbankart.duckdb"
SQL_DIR = ROOT / "sql"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TABLES = OUT / "tables"
SQL_OUT = OUT / "sql_results"
MODELS = OUT / "models"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"
SAMPLE = DATA / "sample"

for _p in (RAW, PROCESSED, WAREHOUSE, POWERBI, FIG, TABLES, SQL_OUT, MODELS, REPORTS, DOCS, SAMPLE):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
START_DATE = "2023-01-01"
END_DATE = "2026-11-30"          # data cut-off (company "today" = 2026-12-01)
FORECAST_WEEKS = 13               # one quarter ahead
CHURN_WINDOW_DAYS = 90            # "churned" = no purchase in next 90 days
COMPANY = "UrbanKart"             # fictional Indian omnichannel retailer

CATEGORIES = ["Electronics", "Fashion", "Home & Kitchen", "Beauty & Personal Care",
              "Grocery & Gourmet", "Sports & Fitness", "Appliances"]

# Ground-truth price elasticities used by the simulator (the analysis must recover them)
TRUE_ELASTICITY = {"Electronics": -1.8, "Fashion": -1.5, "Home & Kitchen": -1.2,
                   "Beauty & Personal Care": -1.0, "Grocery & Gourmet": -0.5,
                   "Sports & Fitness": -1.3, "Appliances": -1.6}
