"""Refund-and-retry, the ledger's invariants, and crash safety."""
import random
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import pytest

from remitroute.failover import REFUND, execute
from remitroute.graph import build_world_graph
from remitroute.payments import IdempotencyConflict, Store, postings_for
from remitroute.router import find_routes
from remitroute.simulator import HiddenWorld, Outage, health_key
from remitroute.world import COUNTRIES, Compliance

T0 = datetime(2027, 1, 11, 20, 0, tzinfo=timezone.utc)
KYC = Compliance(kyc_tier=2)


@pytest.fixture(scope="module")
def g():
    return build_world_graph()


def broken(g, ops, start=T0 - timedelta(hours=1)):
    hw = HiddenWorld.generate(g, T0 - timedelta(days=1), T0 + timedelta(days=10), seed=3)
    hw.outages = {k: [] for k in hw.outages}
    for op in ops:
        hw.outages[op] = [Outage(start, T0 + timedelta(days=9), fail_prob=1.0, slowdown=1.0)]
    return hw


def mto_route(g):
    return next(r for r in find_routes(g, "US", "JP", 2000, T0, KYC) if any("MTO" in h.edge.provider for h in r.hops))


def run(g, hw, r, **kw):
    return execute(g, hw, r, T0, r.send_usd, seed=1, origin="US", destination="JP", rules=KYC, **kw)


def stuck_in_pool(g):
    """The operator dies after the pay-in, so the money is inside its pool when the next hop fails."""
    r = mto_route(g)
    i = next(i for i, h in enumerate(r.hops) if "book transfer" in h.edge.kind)
    hw = broken(g, [])
    for seed in range(200):  # a run whose pay-in succeeded, then break the operator from that moment
        x = execute(g, hw, r, T0, r.send_usd, seed=seed, origin="US", destination="JP", rules=KYC)
        if x.delivered:
            break
    return r, broken(g, [health_key(g, r.hops[i].edge)], start=x.events[i].start), seed


def test_refund_and_retry_rescues_money_stuck_in_a_pool(g):
    r, hw, seed = stuck_in_pool(g)
    kw = dict(seed=seed, origin="US", destination="JP", rules=KYC, max_failovers=2)
    old = execute(g, hw, r, T0, r.send_usd, refund_retry=False, **kw)
    assert not old.delivered
    new = execute(g, hw, r, T0, r.send_usd, **kw)
    assert new.delivered and new.failovers >= 1
    ref = next(e for e in new.events if e.rail == REFUND)
    assert ref.dst == "BANK1:US" and ref.amount_out == pytest.approx(2000)


def held(posts):
    by = defaultdict(int)
    for p in posts:
        if not p.account.startswith(("FEES:", "FX:", "EXTERNAL")):
            by[p.account, p.currency] += p.amount
    return {k: v for k, v in by.items() if v}


def test_refund_reverses_every_fee(g):
    r, hw, seed = stuck_in_pool(g)
    x = execute(g, hw, r, T0, r.send_usd, seed=seed, origin="US", destination="JP", rules=KYC, max_failovers=2)
    cut = next(i for i, e in enumerate(x.events) if e.rail == REFUND)
    assert held(postings_for(x.events[:cut + 1])) == {("BANK1:US", "USD"): 200_000}


def test_every_journal_balances_on_random_transfers(g):
    rnd = random.Random(0)
    ops = sorted({health_key(g, e) for e in g.edges} - {"own-account"})
    refunds = 0
    for k in range(500):
        o, d = rnd.sample(sorted(COUNTRIES), 2)
        amount = rnd.uniform(20, 9000) / g.usd_per_unit[COUNTRIES[o].currency]
        routes = find_routes(g, o, d, amount, T0, KYC)
        if not routes:
            continue
        hw = broken(g, rnd.sample(ops, len(ops) // 3))
        r = rnd.choice(routes)
        x = execute(g, hw, r, T0, r.send_usd, seed=k, origin=o, destination=d, rules=KYC, max_failovers=2)
        posts = postings_for(x.events)
        sums = defaultdict(int)
        for p in posts:
            sums[p.journal, p.currency] += p.amount
        assert not any(sums.values())
        assert len(held(posts)) == 1  # the money is in exactly one place
        refunds += any(e.rail == REFUND for e in x.events)
        if x.delivered:
            (acc, _), _ = next(iter(held(posts).items()))
            assert acc == f"RECEIVER:{d}"
    assert refunds > 5


def save(store, g, tid="a", key="k", digest="h", js=lambda e: {}):
    x = run(g, broken(g, []), mto_route(g))
    return store.create(tid, {}, x.events, js, x.delivered, x.failovers, digest, key)


def test_ledger_is_append_only_and_keys_are_unique(g, tmp_path):
    s = Store(tmp_path / "t.db")
    assert save(s, g) == ("a", True)
    assert save(s, g, tid="b") == ("a", False)
    with pytest.raises(IdempotencyConflict):
        save(s, g, tid="c", digest="other")
    for sql in ("UPDATE postings SET amount=1", "DELETE FROM postings"):
        with pytest.raises(sqlite3.IntegrityError):
            s.db.execute(sql)
    assert s.check()["ok"] and s.counts()["transfers"] == 1


def test_crash_before_commit_leaves_nothing(g, tmp_path):
    s = Store(tmp_path / "t.db")

    def boom(_):
        raise RuntimeError("process died")

    with pytest.raises(RuntimeError):
        save(s, g, js=boom)
    assert Store(tmp_path / "t.db").counts()["transfers"] == 0
    assert save(s, g) == ("a", True)  # the client's retry goes through


def test_check_notices_a_bad_journal(g, tmp_path):
    s = Store(tmp_path / "t.db")
    save(s, g)
    s.db.execute("INSERT INTO postings (transfer_id, journal, memo, account, currency, amount, effective) "
                 "VALUES ('a', 99, 'bug', 'BANK1:US', 'USD', 5, '2027-01-01')")
    assert not s.check()["ok"]
