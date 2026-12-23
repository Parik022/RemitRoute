"""Sliding-window operator health and failover re-routing."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from remitroute.bandit import OperatorHealth
from remitroute.failover import execute, replan
from remitroute.graph import build_world_graph, receiver_id
from remitroute.router import find_routes
from remitroute.simulator import HiddenWorld, Outage, health_key
from remitroute.world import Compliance

T0 = datetime(2027, 1, 11, 20, 0, tzinfo=timezone.utc)  # Mon 15:00 New York


@pytest.fixture(scope="module")
def g():
    return build_world_graph()


def _log(op, ends, fails):
    return pd.DataFrame(dict(kind="x", operator=op, end=pd.to_datetime(ends, utc=True), success=~np.array(fails)))


def test_posterior_starts_at_model_prior():
    oh = OperatorHealth(prior_strength=30)
    p = oh.posterior("MTO-Alpha", T0, 0.02)
    assert p.n == 0 and p.mean == pytest.approx(0.02)


def test_window_counts_only_finished_recent_hops():
    ends = [T0 - timedelta(minutes=m) for m in (5, 20, 40, 90)] + [T0 + timedelta(minutes=5)]
    oh = OperatorHealth.from_hops(_log("MTO-Beta", ends, [True, True, False, True, True]),
                                  window=timedelta(minutes=45))
    assert oh.counts("MTO-Beta", T0) == (3, 2)  # 90 min ago is out of the window, +5 min is in the future
    assert oh.posterior("MTO-Beta", T0, 0.01).mean > 0.05


def test_window_forgets_an_outage():
    ends = [T0 - timedelta(minutes=m) for m in range(1, 30)]
    oh = OperatorHealth.from_hops(_log("ramp", ends, [True] * len(ends)), window=timedelta(minutes=45))
    assert oh.posterior("ramp", T0, 0.01).mean > 0.4
    assert oh.posterior("ramp", T0 + timedelta(hours=2), 0.01).mean == pytest.approx(0.01)


def test_observe_feeds_posterior():
    oh = OperatorHealth()
    for k in range(10):
        oh.observe("SWIFT:x", T0 - timedelta(minutes=k + 1), failed=True)
    assert oh.counts("SWIFT:x", T0) == (10, 10)


def test_thompson_draws_spread_with_little_evidence():
    oh = OperatorHealth(prior_strength=5)
    draws = oh.posterior("op", T0, 0.05).sample(5000, np.random.default_rng(0))
    assert 0.03 < draws.mean() < 0.07 and draws.std() > 0.05


def _broken_world(g, op):
    hw = HiddenWorld.generate(g, T0 - timedelta(days=1), T0 + timedelta(days=10), seed=3)
    for k in hw.outages:
        hw.outages[k] = []
    hw.outages[op] = [Outage(T0 - timedelta(hours=1), T0 + timedelta(days=5), fail_prob=1.0, slowdown=1.0)]
    return hw


def test_failover_routes_around_a_dead_operator(g):
    routes = find_routes(g, "US", "JP", 2000, T0, Compliance(kyc_tier=2))
    r = next(r for r in routes if any("MTO" in h.edge.provider for h in r.hops))
    dead = next(health_key(g, h.edge) for h in r.hops if "MTO" in h.edge.provider)
    hw = _broken_world(g, dead)
    plain = execute(g, hw, r, T0, 2000, seed=1, origin="US", destination="JP", rules=Compliance(kyc_tier=2))
    assert not plain.delivered and plain.failovers == 0
    fo = execute(g, hw, r, T0, 2000, seed=1, origin="US", destination="JP", rules=Compliance(kyc_tier=2),
                 max_failovers=2)
    assert fo.delivered and fo.failovers >= 1 and fo.received > 0
    after = [e for e in fo.events if e.attempt >= 1]
    assert after and all(e.operator != dead for e in after)
    # events are a continuous timeline
    for a, b in zip(fo.events, fo.events[1:]):
        assert b.ready >= a.ready


def test_plain_execution_matches_simulator_order(g):
    r = find_routes(g, "US", "JP", 2000, T0)[0]
    hw = HiddenWorld.generate(g, T0 - timedelta(days=1), T0 + timedelta(days=10), seed=0)
    a = execute(g, hw, r, T0, 2000, seed=5, origin="US", destination="JP")
    b = execute(g, hw, r, T0, 2000, seed=5, origin="US", destination="JP")
    assert a.end == b.end and a.delivered == b.delivered  # same seed, same outcome


def test_replan_excludes_operators(g):
    src = "SENDER:US"
    r = replan(g, "US", "JP", src, 2000, T0, Compliance(kyc_tier=2), 2000, set())
    ops = {health_key(g, h.edge) for h in r.hops}
    r2 = replan(g, "US", "JP", src, 2000, T0, Compliance(kyc_tier=2), 2000, ops - {"own-account"})
    assert r2 is not None
    assert not ({health_key(g, h.edge) for h in r2.hops} & (ops - {"own-account"}))
    assert r2.hops[-1].edge.dst == receiver_id("JP")
