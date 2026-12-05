"""Shared fixtures. Integration tests read pipeline outputs and skip cleanly if the pipeline hasn't run."""
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.config import DB_PATH, OUT, PROCESSED


def _need(path: Path):
    if not path.exists():
        pytest.skip(f"{path.name} missing: run `python run_pipeline.py` first")


@pytest.fixture(scope="session")
def con():
    _need(DB_PATH)
    c = duckdb.connect(str(DB_PATH), read_only=True)
    yield c
    c.close()


@pytest.fixture(scope="session")
def summary():
    p = OUT / "run_summary.json"
    _need(p)
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def processed():
    _need(PROCESSED / "orders.parquet")
    names = ["cities", "customers", "products", "orders", "order_items"]
    return {n: pd.read_parquet(PROCESSED / f"{n}.parquet") for n in names}
