"""Correctness of the Pareto router: against NetworkX and against brute force."""
import random
from datetime import datetime, timedelta, timezone

import networkx as nx
import pytest

from remitroute.graph import Edge, Graph, Node
from remitroute.router import pareto_labels, _to_route
from remitroute.schedule import Schedule

T0 = datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc)
OPEN = Schedule("US", "UTC", always_open=True)
CCYS = ["USD", "EUR", "JPY"]


def random_graph(rng, n=7, p=0.35, time_dependent=False, multi_ccy=False, pct=False):
    g = Graph()
    for i in range(n):
        g.add_node(Node(f"N{i}", "bank", "US", rng.choice(CCYS) if multi_ccy else "USD", f"N{i}"))
    for i in range(n):
        for j in range(n):
            if i == j or rng.random() > p:
                continue
            for _ in range(rng.choice([1, 1, 2])):  # parallel edges = different rails
                sched = OPEN
                if time_dependent and rng.random() < 0.5:
                    o = rng.randint(0, 12)
                    sched = Schedule("US", "UTC", always_open=False, open_hour=o,
                                     cutoff_hour=rng.randint(o + 1, 24))
                g.add_edge(Edge(f"N{i}", f"N{j}", f"r{rng.randint(0, 9)}", "x", sched,
                                p50_min=rng.choice([0.5, 5, 30, 240, 1440]), p90_min=0,
                                fixed_fee_usd=rng.choice([0, 0.5, 2, 10, 30]),
                                pct_fee=rng.choice([0, 0.001, 0.01]) if pct else 0.0,
                                fx_margin=rng.choice([0.0, 0.005, 0.02]) if multi_ccy else 0.0))
    return g


def brute_force_front(g, s, t, amount, depart):
    points = []

    def dfs(node, amt, time, seen):
        if node == t:
            points.append((time, amt))
            return
        for e in g.out[node]:
            if e.dst in seen:
                continue
            r = g.traverse(e, amt, time)
            if r is not None:
                dfs(e.dst, r.amount_out, r.arrive, seen | {e.dst})

    dfs(s, amount, depart, {s})
    front = [p for p in points
             if not any(q[0] <= p[0] and q[1] >= p[1] and q != p for q in points)]
    return sorted({(a, round(b, 6)) for a, b in front})


@pytest.mark.parametrize("seed", range(60))
def test_matches_networkx_on_static_graphs(seed):
    rng = random.Random(seed)
    g = random_graph(rng)
    G = nx.DiGraph()
    for e in g.edges:  # keep the best parallel edge per objective
        for key, w in (("fee", e.fixed_fee_usd), ("time", e.p50_min)):
            if not G.has_edge(e.src, e.dst):
                G.add_edge(e.src, e.dst, fee=float("inf"), time=float("inf"))
            G[e.src][e.dst][key] = min(G[e.src][e.dst][key], w)
    if "N0" not in G or "N6" not in G or not nx.has_path(G, "N0", "N6"):
        assert pareto_labels(g, "N0", "N6", 1e6, T0) == []
        return
    labels = pareto_labels(g, "N0", "N6", 1e6, T0)
    best_fee = 1e6 - max(l.amount for l in labels)
    best_time = min(l.arrive for l in labels) - T0
    assert best_fee == pytest.approx(nx.shortest_path_length(G, "N0", "N6", weight="fee"))
    assert best_time.total_seconds() / 60 == pytest.approx(
        nx.shortest_path_length(G, "N0", "N6", weight="time"))


@pytest.mark.parametrize("seed", range(80))
def test_pareto_front_matches_brute_force(seed):
    rng = random.Random(1000 + seed)
    g = random_graph(rng, n=6, p=0.45, time_dependent=True, multi_ccy=True, pct=True)
    amount = rng.choice([100, 2000, 50_000])
    depart = T0 + timedelta(hours=rng.randint(0, 72))
    got = sorted({(l.arrive, round(l.amount, 6)) for l in pareto_labels(g, "N0", "N5", amount, depart)})
    assert got == brute_force_front(g, "N0", "N5", amount, depart)


def test_route_replay_matches_label():
    rng = random.Random(7)
    g = random_graph(rng, n=6, p=0.6, time_dependent=True, multi_ccy=True, pct=True)
    for lab in pareto_labels(g, "N0", "N5", 5000, T0):
        r = _to_route(g, lab, 5000, T0, None)
        assert r.arrive == lab.arrive and r.received == pytest.approx(lab.amount)
        assert all(h.start >= h.ready and h.arrive >= h.start for h in r.hops)
        assert all(a.edge.dst == b.edge.src for a, b in zip(r.hops, r.hops[1:]))
