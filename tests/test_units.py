"""Fast unit tests for pure analytical helpers (no pipeline run needed)."""
import numpy as np
import pandas as pd

from src import analysis as A
from src import ml
from src.dashboard import _label_positions


def test_wape():
    assert np.isclose(ml._wape(np.array([10, 10]), np.array([12, 8])), 0.2)


def test_decile_lift_is_ordered_and_complete():
    rng = np.random.default_rng(0)
    p = rng.random(2000)
    y = (rng.random(2000) < p).astype(int)
    t = ml._decile_lift(y, p)
    assert len(t) == 10
    assert np.isclose(t.cum_capture.iloc[-1], 1.0)
    assert t.churn_rate.iloc[0] > t.churn_rate.iloc[-1]


def test_rfm_segments_cover_every_customer(monkeypatch):
    monkeypatch.setattr(A, "_save", lambda df, name: df)          # don't overwrite real outputs
    rng = np.random.default_rng(1)
    n = 500
    rfm = pd.DataFrame({"customer_id": [f"C{i}" for i in range(n)], "recency_days": rng.integers(1, 900, n),
                        "frequency": rng.integers(1, 20, n), "monetary": rng.gamma(2, 5000, n)})
    df, seg = A.rfm_segments(rfm)
    assert len(df) == n and df.segment.notna().all()
    assert np.isclose(seg.customer_share.sum(), 1, atol=0.01)
    assert set(seg.segment) <= set(A.SEGMENT_ACTION)


def test_label_positions_separate_overlapping_points():
    pos = _label_positions(np.array([0.1, 0.1, 0.5]), np.array([1.0, 1.0, 2.0]), np.array(["A", "B", "C"]))
    assert len(pos) == 3 and pos[0] != pos[1]
