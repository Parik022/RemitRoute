"""Turn the trained hop models into per-hop delay distributions and failure probabilities.

For each hop we get a P50 and a conformal P90 of log1p(latency) and treat log1p(latency)
as normal between them: mu = q50, sigma = (q90 - q50) / z90. That is enough to sample
whole paths (risk.py), which is what makes "arrives by the deadline with 90% probability"
answerable: P90s of hops do not add up, samples do.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..graph import Edge, Graph
from ..simulator import health_key
from .features import CATEGORICAL, HealthTracker, _calendar_features

Z90 = 1.2815515655446004
DEFAULT_DIR = Path(__file__).resolve().parents[3] / "models"


@dataclass
class HopForecast:
    mu: float  # log1p(minutes)
    sigma: float
    p_fail: float

    @property
    def p50_min(self) -> float:
        return float(np.expm1(self.mu))

    @property
    def p90_min(self) -> float:
        return float(np.expm1(self.mu + Z90 * self.sigma))


class HopPredictor:
    def __init__(self, model_dir: Path | str = DEFAULT_DIR, health: HealthTracker | None = None,
                 conformal: str = "mondrian"):
        d = Path(model_dir)
        self.q50 = lgb.Booster(model_file=str(d / "hop_q50.txt"))
        self.q90 = lgb.Booster(model_file=str(d / "hop_q90.txt"))
        self.fail = lgb.Booster(model_file=str(d / "hop_fail.txt"))
        conf = json.loads((d / "conformal.json").read_text())
        # conformal: "mondrian" (per edge kind), "global", or "off" (raw quantile model, ablation)
        self.global_off = conf["global_offset_log"] if conformal != "off" else 0.0
        self.kind_off = conf["per_kind_offset_log"] if conformal == "mondrian" else {}
        self.health = health or HealthTracker()
        self.features = self.q90.feature_name()
        self.categories = dict(zip(CATEGORICAL, self.q90.pandas_categorical))

    def frame(self, g: Graph, hops: list[tuple[Edge, datetime, float, int]], now: datetime) -> pd.DataFrame:
        """hops: (edge, expected start, amount in USD, hop index). Health is taken at `now`:
        the router only knows what has finished by the time it plans."""
        rows = []
        for e, start, amount_usd, j in hops:
            op = health_key(g, e)
            r = dict(edge_id=e.id, kind=e.kind, operator=op,
                     src_country=g.nodes[e.src].country or "GLOBAL",
                     dst_country=g.nodes[e.dst].country or "GLOBAL",
                     start=pd.Timestamp(start), planned_p50_log=np.log1p(e.p50_min),
                     planned_p90_log=np.log1p(e.p90_min), prior_success=e.success_prob,
                     amount_usd_log=np.log1p(amount_usd), always_open=e.schedule.always_open, hop=j)
            r.update(self.health.features(op, pd.Timestamp(now)))
            rows.append(r)
        df = pd.DataFrame(rows)
        df["start"] = pd.to_datetime(df["start"], utc=True)
        df = df.join(_calendar_features(df))
        for c in CATEGORICAL:
            df[c] = pd.Categorical(df[c], categories=self.categories[c])
        return df

    def forecast(self, g: Graph, hops: list[tuple[Edge, datetime, float, int]], now: datetime) -> list[HopForecast]:
        if not hops:
            return []
        X = self.frame(g, hops, now)[self.features]
        q50 = self.q50.predict(X)
        q90 = self.q90.predict(X) + np.array([self.kind_off.get(k, self.global_off) for k in X["kind"].astype(str)])
        pf = self.fail.predict(X)
        sig = np.maximum(q90 - q50, 1e-3) / Z90
        return [HopForecast(float(m), float(s), float(p)) for m, s, p in zip(q50, sig, pf)]


class ReplayPredictor(HopPredictor):
    """Same models, for live use after the simulated log ends.

    Operator health for a query at time t is read at the same weekday and time of day in
    the last full week of the log, so a demo or the API sees realistic health features
    (including any outage running at that moment of the replayed week).
    """

    def __init__(self, *args, log_end: datetime, **kw):
        super().__init__(*args, **kw)
        end = pd.Timestamp(log_end).tz_convert("UTC").normalize()
        self.week_start = end - pd.Timedelta(days=7 + end.weekday())  # a Monday, a full week before the end

    def map_time(self, now: datetime) -> datetime:
        ts = pd.Timestamp(now).tz_convert("UTC")
        offset = pd.Timedelta(days=ts.weekday(), hours=ts.hour, minutes=ts.minute, seconds=ts.second)
        return (self.week_start + offset).to_pydatetime()

    def forecast(self, g, hops, now):
        return super().forecast(g, hops, self.map_time(now))
