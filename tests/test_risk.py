"""Monte Carlo deadline routing, with a stub predictor (no trained models needed)."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from remitroute.graph import build_world_graph
from remitroute.ml.predictor import HopForecast
from remitroute.risk import (RiskProfile, pick_chance_constrained, profile_routes,
                             route_with_deadline, simulate_route)
from remitroute.router import find_routes
from remitroute.world import Compliance

T0 = datetime(2026, 12, 21, 20, 0, tzinfo=timezone.utc)  # Mon 15:00 New York


class StubPredictor:
    """Learned delays = configured p50 (tiny spread); SWIFT made slow and wide."""

    def __init__(self, swift_mu=np.log1p(1800), swift_sigma=0.8, p_fail=0.0):
        self.swift = (swift_mu, swift_sigma)
        self.p_fail = p_fail

    def forecast(self, g, hops, now):
        out = []
        for e, _, _, _ in hops:
            if e.kind == "SWIFT":
                out.append(HopForecast(*self.swift, self.p_fail))
            else:
                out.append(HopForecast(float(np.log1p(e.p50_min)), 1e-3, self.p_fail))
        return out


@pytest.fixture(scope="module")
def g():
    return build_world_graph()


def test_tight_spread_reproduces_deterministic_arrival(g):
    r = find_routes(g, "US", "JP", 2000, T0)[0]
    fc = StubPredictor().forecast(g, [(h.edge, h.start, 0, 0) for h in r.hops], T0)
    t, ok = simulate_route(r, fc, T0, 200, np.random.default_rng(0))
    assert ok.all()
    assert np.allclose(t, r.duration.total_seconds() / 60, atol=0.5)


def test_failures_are_sampled(g):
    r = find_routes(g, "US", "JP", 2000, T0)[0]
    fc = StubPredictor(p_fail=0.2).forecast(g, [(h.edge, h.start, 0, 0) for h in r.hops], T0)
    _, ok = simulate_route(r, fc, T0, 4000, np.random.default_rng(0))
    n_hops = sum(f is not None for f in fc)
    assert ok.mean() == pytest.approx(0.8 ** n_hops, abs=0.03)


def test_slow_swift_is_rejected_for_a_tight_deadline(g):
    rules = Compliance(kyc_tier=1)
    routes = find_routes(g, "US", "JP", 2000, T0, rules)
    profiles = profile_routes(g, routes, T0, StubPredictor(), T0 + timedelta(hours=6))
    best = pick_chance_constrained(profiles, 0.9)
    assert "SWIFT" not in best.route.rails and best.p_on_time >= 0.9
    swift = [p for p in profiles if "SWIFT" in p.route.rails]
    assert swift and all(p.p_on_time < 0.9 for p in swift)


def test_pick_prefers_cheapest_that_clears_confidence():
    class R:  # minimal route stand-in
        def __init__(self, c):
            self.cost_usd = c
    ps = [RiskProfile(R(5), 1, 0.85, None, None, []), RiskProfile(R(9), 1, 0.95, None, None, []),
          RiskProfile(R(20), 1, 0.99, None, None, [])]
    assert pick_chance_constrained(ps, 0.9).route.cost_usd == 9
    assert pick_chance_constrained(ps, 0.999).route.cost_usd == 20  # none clear: most reliable


def test_route_with_deadline_end_to_end(g):
    class P(StubPredictor):
        pass
    best, profiles = route_with_deadline(g, "US", "MX", 500, T0, T0 + timedelta(hours=48), P(),
                                         Compliance(kyc_tier=2))
    assert best in profiles and best.p_on_time >= 0.9
    assert best.route.cost_usd == min(p.route.cost_usd for p in profiles if p.p_on_time >= 0.9)
