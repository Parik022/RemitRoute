import numpy as np
import pandas as pd
import pytest

from remitroute.ml.features import _health_features
from remitroute.ml.train_eta import conformal_offset


def _hops(rows):
    df = pd.DataFrame(rows, columns=["operator", "start", "end", "success", "latency_min", "planned_p50_min"])
    df["start"] = pd.to_datetime(df.start, utc=True)
    df["end"] = pd.to_datetime(df.end, utc=True)
    return df


def test_health_features_only_see_finished_hops():
    df = _hops([
        ("A", "2026-01-01 10:00", "2026-01-01 10:05", False, 5, 1),   # finished before row 2 starts
        ("A", "2026-01-01 10:01", "2026-01-01 10:30", False, 29, 1),  # still running when row 2 starts
        ("A", "2026-01-01 10:10", "2026-01-01 10:11", True, 1, 1),
        ("B", "2026-01-01 10:10", "2026-01-01 10:11", True, 1, 1),    # other operator: no history
        ("A", "2026-01-01 12:00", "2026-01-01 12:01", True, 1, 1),    # 1h window has nothing
    ])
    f = _health_features(df)
    assert f.loc[2, "op_n_1h"] == 1 and f.loc[2, "op_fail_rate_1h"] == 1.0
    assert np.isnan(f.loc[3, "op_fail_rate_1h"]) and f.loc[3, "op_n_24h"] == 0
    assert f.loc[4, "op_n_1h"] == 0 and f.loc[4, "op_n_24h"] == 3
    assert f.loc[4, "op_fail_rate_24h"] == pytest.approx(2 / 3)


def test_conformal_offset_gives_coverage():
    rng = np.random.default_rng(0)
    cal, test = rng.normal(size=5000), rng.normal(size=20000)
    off = conformal_offset(cal, 0.9)
    assert np.mean(test <= off) == pytest.approx(0.9, abs=0.01)
