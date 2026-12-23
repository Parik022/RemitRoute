"""Sliding-window Bayesian operator health (a Thompson-sampling bandit over providers).

The LightGBM failure model is trained offline. It sees live health only through rolling
1 h / 24 h features, and it was fit on a past year. A provider can break in a way the
model has never seen, so the router keeps a second, fast-moving estimate per operator:

    prior      Beta(k * p_model, k * (1 - p_model))      the model's forecast, worth k hops
    evidence   failures f out of n hops that finished in the last `window`
    posterior  Beta(k * p_model + f, k * (1 - p_model) + n - f)

Old evidence falls out of the window, so the estimate recovers when the outage ends
(non-stationary bandit: sliding-window Thompson sampling, Garivier & Moulines 2011).

Inside the Monte Carlo, each sampled path draws its own failure rate from the posterior
(Thompson sampling). With little evidence the posterior is wide, which widens the
on-time distribution, so the chance constraint pushes away from operators that look
sick or that nobody has used recently, without a hard-coded "circuit breaker" rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .graph import Edge, Graph
from .ml.features import _ns
from .ml.predictor import HopForecast
from .simulator import health_key


@dataclass
class Posterior:
    alpha: float  # pseudo-failures
    beta: float  # pseudo-successes
    n: int  # real hops in the window
    failures: int

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return rng.beta(self.alpha, self.beta, size)


class OperatorHealth:
    """Per-operator failure counts over a sliding time window.

    Fed from the fleet's hop log (every hop any customer sent, known once it finishes)
    and from the router's own transfers through `observe`.
    """

    def __init__(self, window: timedelta = timedelta(minutes=45), prior_strength: float = 30.0):
        self.window = window
        self.k = prior_strength
        self._log: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # op -> (sorted end ns, cum fails)
        self._extra: dict[str, list[tuple[int, bool]]] = {}

    @classmethod
    def from_hops(cls, hops: pd.DataFrame, **kw) -> "OperatorHealth":
        oh = cls(**kw)
        h = hops[~hops.kind.isin(["debit", "credit"])]
        ends = _ns(h["end"])
        fails = (~h.success.to_numpy()).astype(np.int64)
        for op, idx in h.groupby("operator").indices.items():
            order = np.argsort(ends[idx], kind="stable")
            oh._log[op] = (ends[idx][order], np.concatenate([[0], np.cumsum(fails[idx][order])]))
        return oh

    def observe(self, operator: str, finished: datetime, failed: bool) -> None:
        self._extra.setdefault(operator, []).append((pd.Timestamp(finished).value, failed))

    def counts(self, operator: str, now: datetime) -> tuple[int, int]:
        """(hops, failures) that finished in (now - window, now)."""
        t = pd.Timestamp(now).value
        lo_t = t - int(self.window.total_seconds() * 1e9)
        n = f = 0
        data = self._log.get(operator)
        if data is not None:
            ends, cf = data
            lo = np.searchsorted(ends, lo_t, side="right")
            hi = np.searchsorted(ends, t, side="left")
            n, f = int(hi - lo), int(cf[hi] - cf[lo])
        for te, failed in self._extra.get(operator, ()):
            if lo_t < te < t:
                n, f = n + 1, f + int(failed)
        return n, f

    def posterior(self, operator: str, now: datetime, p_prior: float) -> Posterior:
        n, f = self.counts(operator, now)
        p = float(np.clip(p_prior, 1e-4, 1 - 1e-4))
        return Posterior(self.k * p + f, self.k * (1 - p) + n - f, n, f)

    def sampler(self, now: datetime):
        """A fail sampler for risk.profile_routes: per-path Thompson draws per hop."""
        cache: dict[tuple[str, float], Posterior] = {}

        def draw(g: Graph, e: Edge, fc: HopForecast, n: int, rng: np.random.Generator) -> np.ndarray:
            op = health_key(g, e)
            key = (op, round(fc.p_fail, 4))
            if key not in cache:
                cache[key] = self.posterior(op, now, fc.p_fail)
            return cache[key].sample(n, rng)

        return draw
