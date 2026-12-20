import time
from datetime import datetime, timezone

import pytest

from remitroute.graph import build_world_graph
from remitroute.router import find_routes, pick
from remitroute.world import COUNTRIES, Compliance

T0 = datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def g():
    return build_world_graph()


def usd(g, cc, amount_usd):
    return amount_usd / g.usd_per_unit[COUNTRIES[cc].currency]


def test_every_corridor_has_a_route(g):
    t = time.perf_counter()
    n = 0
    for a in COUNTRIES:
        for b in COUNTRIES:
            if a != b:
                routes = find_routes(g, a, b, usd(g, a, 500), T0)
                assert routes, (a, b)
                fast, cheap = pick(routes, "fastest"), pick(routes, "cheapest")
                assert fast.arrive <= cheap.arrive and cheap.cost_usd <= fast.cost_usd
                n += 1
    per_query_ms = (time.perf_counter() - t) / n * 1000
    assert per_query_ms < 250, per_query_ms


def test_domestic_transfer_works(g):
    routes = find_routes(g, "IN", "IN", 10_000, T0)
    assert pick(routes, "fastest").rails == ["UPI"]


def test_pareto_set_is_sorted_and_nondominated(g):
    routes = find_routes(g, "US", "JP", 2000, T0)
    for i, r in enumerate(routes):
        for s in routes[i + 1:]:
            assert r.arrive <= s.arrive
            assert not (s.arrive <= r.arrive and s.cost_usd < r.cost_usd)


def test_india_lrs_cap_blocks_large_outbound(g):
    assert find_routes(g, "IN", "US", usd(g, "IN", 300_000), T0) == []
    assert find_routes(g, "IN", "US", usd(g, "IN", 200_000), T0, Compliance(kyc_tier=2))


def test_basic_kyc_cannot_use_stablecoins(g):
    rails = {k for r in find_routes(g, "US", "PH", 3000, T0) for k in r.rails}
    assert not any("USDC" in k for k in rails)


def test_blocked_corridor_and_rail(g):
    assert find_routes(g, "US", "JP", 2000, T0, Compliance(blocked_corridors={("US", "JP")})) == []
    rules = Compliance(blocked_edge_kinds={"MTO-Alpha book transfer", "MTO-Beta book transfer"})
    rails = {k for r in find_routes(g, "US", "JP", 2000, T0, rules) for k in r.rails}
    assert "MTO-Alpha book transfer" not in rails and rails


def test_large_amount_falls_back_to_swift(g):
    routes = find_routes(g, "US", "JP", 200_000, T0, Compliance(kyc_tier=2))
    assert routes and all("SWIFT" in r.rails for r in routes)


def test_money_is_conserved_or_lost_never_created(g):
    for r in find_routes(g, "GB", "KE", 1000, T0, Compliance(kyc_tier=2)):
        assert r.cost_usd > 0
