"""Hop-level features for the delivery-time and success models.

Everything here is computable at the moment a hop starts, from the static graph, the
calendar and *earlier* log events. `hidden_*` columns are never used.

The most useful family is live operator health: for the operator behind a hop (an MTO, a
bank's wire desk, a rail in one country), what fraction of its hops failed, and how slow
were they relative to plan, over the last hour and the last day, counting only hops that
had already finished. That is how a production router notices an outage it was never told
about.
"""
from __future__ import annotations

from datetime import time, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

from ..graph import build_world_graph
from ..schedule import _holiday_calendar
from ..world import COUNTRIES

CATEGORICAL = ["kind", "operator", "src_country", "dst_country"]
WINDOWS = {"1h": pd.Timedelta(hours=1), "24h": pd.Timedelta(hours=24)}


@lru_cache(maxsize=1)
def _edge_index():
    g = build_world_graph()
    return {e.id: e for e in g.edges}


def _calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    edges = _edge_index()
    tz = df.edge_id.map(lambda i: edges[i].schedule.tz)
    cutoff = df.edge_id.map(lambda i: edges[i].schedule.cutoff_hour if not edges[i].schedule.always_open else 24)
    out = pd.DataFrame(index=df.index)
    hour = np.zeros(len(df))
    wday = np.zeros(len(df), dtype=int)
    to_cut = np.full(len(df), np.nan)
    pre_hol = np.zeros(len(df), dtype=bool)
    for z in tz.unique():
        m = (tz == z).to_numpy()
        local = df.loc[m, "start"].dt.tz_convert(z)
        hour[m] = local.dt.hour + local.dt.minute / 60
        wday[m] = local.dt.day_of_week
        c = cutoff[m].to_numpy()
        tc = (c - hour[m]) * 60
        to_cut[m] = np.where(c < 24, tc, np.nan)
        countries = df.loc[m, "src_country"].to_numpy()
        dates = (local.dt.normalize() + pd.Timedelta(days=1)).dt.date.to_numpy()
        pre_hol[m] = [cc in COUNTRIES and d in _holiday_calendar(cc) for cc, d in zip(countries, dates)]
    out["local_hour"] = hour
    out["local_weekday"] = wday
    out["is_weekend"] = wday >= 5
    out["minutes_to_cutoff"] = to_cut
    out["pre_holiday"] = pre_hol
    return out


def _ns(s: pd.Series) -> np.ndarray:
    return s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]").view("i8")


def _health_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling per-operator stats from hops that ended strictly before this hop started."""
    out = pd.DataFrame(index=df.index)
    ratio = np.log((df.latency_min + 0.01) / (df.planned_p50_min + 0.01))
    for name in WINDOWS:
        for col in ("n", "fail_rate", "slow_ratio"):
            out[f"op_{col}_{name}"] = np.nan
    for op, idx in df.groupby("operator").groups.items():
        sub = df.loc[idx]
        end_ns = _ns(sub["end"])
        order = np.argsort(end_ns, kind="stable")
        ends = end_ns[order]
        fails = (~sub.success.to_numpy()[order]).astype(float)
        rat = ratio.loc[idx].to_numpy()[order]
        c_n = np.concatenate([[0], np.arange(1, len(ends) + 1)])
        c_f = np.concatenate([[0], np.cumsum(fails)])
        c_r = np.concatenate([[0], np.cumsum(rat)])
        starts = _ns(sub["start"])
        hi = np.searchsorted(ends, starts, side="left")  # ends < start
        for name, w in WINDOWS.items():
            lo = np.searchsorted(ends, starts - int(w.total_seconds() * 1e9), side="right")
            n = c_n[hi] - c_n[lo]
            with np.errstate(invalid="ignore", divide="ignore"):
                out.loc[idx, f"op_n_{name}"] = n
                out.loc[idx, f"op_fail_rate_{name}"] = np.where(n > 0, (c_f[hi] - c_f[lo]) / n, np.nan)
                out.loc[idx, f"op_slow_ratio_{name}"] = np.where(n > 0, (c_r[hi] - c_r[lo]) / n, np.nan)
    return out


def build_features(hops: pd.DataFrame) -> pd.DataFrame:
    """Return a feature frame aligned with `hops` (own-account debit/credit hops dropped)."""
    df = hops[~hops.kind.isin(["debit", "credit"])].copy()
    X = pd.DataFrame(index=df.index)
    for c in CATEGORICAL:
        X[c] = df[c].astype("category")
    X["planned_p50_log"] = np.log1p(df.planned_p50_min)
    X["planned_p90_log"] = np.log1p(df.planned_p90_min)
    X["prior_success"] = df.prior_success
    X["amount_usd_log"] = np.log1p(df.amount_usd)
    X["always_open"] = df.always_open
    X["hop"] = df.hop
    X = X.join(_calendar_features(df)).join(_health_features(df))
    return X


def feature_names(X: pd.DataFrame) -> list[str]:
    return list(X.columns)


class HealthTracker:
    """Live operator health at query time, from a log of finished hops.

    Same definitions as the training features: counts, failure rate and mean log
    slowness over the last 1 h and 24 h, using only hops that ended before `t`.
    """

    def __init__(self, hops: pd.DataFrame | None = None):
        self._ops: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if hops is None or hops.empty:
            return
        h = hops[~hops.kind.isin(["debit", "credit"])]
        ratio = np.log((h.latency_min + 0.01) / (h.planned_p50_min + 0.01)).to_numpy()
        ends_all = _ns(h["end"])
        fails_all = (~h.success.to_numpy()).astype(float)
        for op, idx in h.groupby("operator").indices.items():
            order = np.argsort(ends_all[idx], kind="stable")
            ends = ends_all[idx][order]
            self._ops[op] = (ends,
                             np.concatenate([[0], np.arange(1, len(ends) + 1)]),
                             np.concatenate([[0], np.cumsum(fails_all[idx][order])]),
                             np.concatenate([[0], np.cumsum(ratio[idx][order])]))

    def features(self, operator: str, t: pd.Timestamp) -> dict[str, float]:
        out = {}
        data = self._ops.get(operator)
        t_ns = pd.Timestamp(t).tz_convert("UTC").tz_localize(None).value
        for name, w in WINDOWS.items():
            if data is None:
                out.update({f"op_n_{name}": 0.0, f"op_fail_rate_{name}": np.nan, f"op_slow_ratio_{name}": np.nan})
                continue
            ends, c_n, c_f, c_r = data
            hi = np.searchsorted(ends, t_ns, side="left")
            lo = np.searchsorted(ends, t_ns - int(w.total_seconds() * 1e9), side="right")
            n = c_n[hi] - c_n[lo]
            out[f"op_n_{name}"] = float(n)
            out[f"op_fail_rate_{name}"] = (c_f[hi] - c_f[lo]) / n if n else np.nan
            out[f"op_slow_ratio_{name}"] = (c_r[hi] - c_r[lo]) / n if n else np.nan
        return out
