from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from remitroute.graph import build_world_graph
from remitroute.simulator import HiddenWorld, health_key, simulate, simulate_hop


@pytest.fixture(scope="module")
def logs():
    return simulate(date(2026, 3, 2), days=3, per_day=150, seed=11)


def test_deterministic_given_seed(logs):
    tr2, hp2, _ = simulate(date(2026, 3, 2), days=3, per_day=150, seed=11)
    tr, hp, _ = logs
    assert tr.equals(tr2) and hp.equals(hp2)


def test_hop_chains_are_consistent(logs):
    tr, hp, _ = logs
    for tid, grp in hp.groupby("transfer_id"):
        grp = grp.sort_values("hop")
        assert list(grp.hop) == list(range(len(grp)))
        assert (grp.start >= grp.ready).all() and (grp["end"] >= grp.start).all()
        assert list(grp.ready.iloc[1:]) == list(grp["end"].iloc[:-1])
        # a transfer stops at its first failed hop
        assert grp.success.iloc[:-1].all()


def test_statuses_and_propensities(logs):
    tr, _, _ = logs
    assert set(tr.status) <= {"delivered", "failed", "no_route"}
    routed = tr[tr.status != "no_route"]
    assert ((routed.propensity > 0) & (routed.propensity <= 1)).all()
    assert (tr[tr.status == "failed"].delivered_usd == 0).all()
    d = tr[tr.status == "delivered"]
    assert (d.delivered_usd <= d.amount_usd + 1e-9).all()


def test_outage_makes_hops_fail_more_and_run_slower():
    g = build_world_graph()
    t0 = datetime(2026, 3, 2, 12, tzinfo=timezone.utc)
    hw = HiddenWorld.generate(g, t0, t0 + timedelta(days=30), seed=3)
    e = next(e for e in g.edges if e.kind == "MTO-Alpha book transfer")
    key = health_key(g, e)
    out = hw.outages[key][0]
    hw.rng = np.random.default_rng(0)
    normal_t = out.end + timedelta(hours=1)
    if hw.outage_at(key, normal_t):
        pytest.skip("back-to-back outages")
    during = [simulate_hop(g, hw, e, 1000, out.start, 1000) for _ in range(400)]
    after = [simulate_hop(g, hw, e, 1000, normal_t, 1000) for _ in range(400)]
    assert np.mean([o.success for o in during]) < np.mean([o.success for o in after]) - 0.2
    assert np.median([o.latency_min for o in during]) > 2 * np.median([o.latency_min for o in after])
