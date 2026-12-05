"""Model-quality gates and ground-truth recovery checks (the simulator's truths are known)."""
import pandas as pd

from src.config import SQL_OUT, TABLES


def test_forecast_beats_seasonal_naive(summary):
    w = summary["forecast_wape_units"]
    assert w["gbm"] < w["seasonal_naive"]
    assert w["gbm"] < 0.20


def test_churn_model_is_useful(summary):
    assert summary["churn"]["roc_auc"] > 0.75


def test_ab_test_has_no_sample_ratio_mismatch(summary):
    assert summary["ab_test"]["srm_p_value"] > 0.01


def test_ab_test_recovers_mobile_effect(summary):           # truth: +15% on mobile, -3% on desktop
    ab = pd.read_csv(TABLES / "ab_test_results.csv").set_index("segment")
    assert ab.loc["device=mobile", "significant"]
    assert ab.loc["device=mobile", "ci_low_pp"] > 0
    assert not ab.loc["device=desktop", "significant"]


def test_price_elasticities_are_negative(summary):
    el = pd.read_csv(TABLES / "price_elasticity.csv")
    assert (el.estimated_elasticity < 0).all()


def test_late_first_delivery_reduces_repeat_purchase(summary):   # truth: late delivery raises churn
    ld = pd.read_csv(SQL_OUT / "08_late_delivery_impact.csv").set_index(["tier", "first_delivery"])
    assert ld.loc[("All tiers", "Late"), "repeat_rate_90d"] < ld.loc[("All tiers", "On time"), "repeat_rate_90d"]
