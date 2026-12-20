"""Time-dependent, multi-objective route search.

Finds every Pareto-optimal route between two accounts on two criteria:
  * arrival time (earlier is better), with cut-offs, weekends and holidays on each hop
  * amount delivered (more is better), after fees and FX margins on each hop

Algorithm: Martins-style multi-criteria label setting. A label is (arrival, amount) at a
node; label B is dominated by A at the same node if A arrives no later with no less money.
Labels are popped in lexicographic (arrival, -amount) order, so a popped label is final.
This is exact because every hop is FIFO in time and non-decreasing in amount (see
graph.py), and compliance caps are checked against the *send* amount before the search.

Later the fixed p50 latency per hop is replaced by ML-predicted, time-dependent delays,
and the deterministic arrival by a Monte Carlo delivery-time distribution.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

from .graph import Edge, Graph, HopResult, receiver_id, sender_id
from .world import Compliance

LatencyFn = Callable[[Edge, datetime, float], float]  # (edge, start time, amount) -> minutes


@dataclass
class _Label:
    node: str
    arrive: datetime
    amount: float
    parent: "_Label | None"
    edge: Edge | None
    alive: bool = True


@dataclass
class Hop:
    edge: Edge
    amount_in: float
    amount_out: float
    ccy_in: str
    ccy_out: str
    fee: float
    fx_rate: float | None
    ready: datetime  # when the money reached the hop's source
    start: datetime  # when the hop actually started (after waiting for its schedule)
    arrive: datetime

    @property
    def wait(self) -> timedelta:
        return self.start - self.ready


@dataclass
class Route:
    hops: list[Hop]
    send_amount: float
    send_ccy: str
    received: float
    recv_ccy: str
    send_usd: float
    cost_usd: float  # value lost vs converting the whole amount at mid-market
    depart: datetime
    arrive: datetime
    success_prob: float
    naive_p90: timedelta  # sum of hop p90s; NOT a real P90, kept to show why Monte Carlo is needed

    @property
    def duration(self) -> timedelta:
        return self.arrive - self.depart

    @property
    def cost_pct(self) -> float:
        return 100 * self.cost_usd / self.send_usd

    @property
    def rails(self) -> list[str]:
        return [h.edge.kind for h in self.hops if h.edge.kind not in ("debit", "credit")]

    def score(self, usd_per_hour: float) -> float:
        """Generalised cost: dollars plus a price on time (the sender's lambda)."""
        return self.cost_usd + usd_per_hour * self.duration.total_seconds() / 3600


def _dominates(a: _Label, b: _Label) -> bool:
    return a.arrive <= b.arrive and a.amount >= b.amount


def pareto_labels(g: Graph, source: str, target: str, amount: float, depart: datetime,
                  latency: LatencyFn | None = None, max_labels_per_node: int = 64) -> list[_Label]:
    counter = itertools.count()
    start = _Label(source, depart, amount, None, None)
    bags: dict[str, list[_Label]] = {source: [start]}
    heap = [(depart, -amount, next(counter), start)]
    results: list[_Label] = []
    while heap:
        _, _, _, lab = heapq.heappop(heap)
        if not lab.alive:
            continue
        if lab.node == target:
            results.append(lab)
            continue  # never route through the receiver
        for e in g.out.get(lab.node, ()):
            lat = None if latency is None else latency(e, e.schedule.next_start(lab.arrive), lab.amount)
            hop = g.traverse(e, lab.amount, lab.arrive, lat)
            if hop is None:
                continue
            new = _Label(e.dst, hop.arrive, hop.amount_out, lab, e)
            bag = bags.setdefault(e.dst, [])
            if any(o.alive and _dominates(o, new) for o in bag):
                continue
            for o in bag:
                if o.alive and _dominates(new, o):
                    o.alive = False
            bag[:] = [o for o in bag if o.alive]
            if len(bag) >= max_labels_per_node:  # safety valve; never hit on the world graph
                continue
            bag.append(new)
            heapq.heappush(heap, (new.arrive, -new.amount, next(counter), new))
    return [r for r in results if r.alive]


def _to_route(g: Graph, lab: _Label, amount: float, depart: datetime,
              latency: LatencyFn | None) -> Route:
    chain: list[_Label] = []
    cur: _Label | None = lab
    while cur is not None and cur.edge is not None:
        chain.append(cur)
        cur = cur.parent
    chain.reverse()
    hops: list[Hop] = []
    amt, t, prob, p90 = amount, depart, 1.0, 0.0
    for c in chain:
        e = c.edge
        assert e is not None
        lat = None if latency is None else latency(e, e.schedule.next_start(t), amt)
        r: HopResult = g.traverse(e, amt, t, lat)  # type: ignore[assignment]
        hops.append(Hop(e, amt, r.amount_out, g.nodes[e.src].currency, g.nodes[e.dst].currency,
                        r.fee, r.fx_rate, t, r.start, r.arrive))
        amt, t = r.amount_out, r.arrive
        prob *= e.success_prob
        p90 += e.p90_min
    src_ccy = g.nodes[chain[0].edge.src].currency if chain else ""
    dst_ccy = g.nodes[lab.node].currency
    cost = g.to_usd(amount, src_ccy) - g.to_usd(amt, dst_ccy)
    return Route(hops, amount, src_ccy, amt, dst_ccy, g.to_usd(amount, src_ccy), cost, depart, t, prob, timedelta(minutes=p90))


def find_routes(g: Graph, origin: str, destination: str, amount: float, depart: datetime,
                rules: Compliance | None = None, latency: LatencyFn | None = None,
                full_graph: bool = False) -> list[Route]:
    """All Pareto-optimal routes from a sender in `origin` to a receiver in `destination`.

    `amount` is in the origin currency. Routes come back fastest first (and therefore
    most expensive first).
    """
    rules = rules or Compliance()
    src, dst = sender_id(origin), receiver_id(destination)
    send_usd = g.to_usd(amount, g.nodes[src].currency)
    keep = None if full_graph else g.corridor_nodes(origin, destination)
    fg = g.filtered(send_usd, origin, destination, rules, keep)
    labels = pareto_labels(fg, src, dst, amount, depart, latency)
    routes = [_to_route(fg, lab, amount, depart, latency) for lab in labels]
    routes.sort(key=lambda r: (r.arrive, r.cost_usd))
    return routes


def pick(routes: list[Route], objective: str = "balanced", usd_per_hour: float = 1.0,
         deadline: datetime | None = None) -> Route | None:
    """Choose one route from the Pareto set.

    cheapest | fastest | balanced (min cost + lambda * hours) | deadline (cheapest that
    arrives by `deadline`; deterministic for now, chance-constrained once ETAs are learned).
    """
    if not routes:
        return None
    if objective == "cheapest":
        return min(routes, key=lambda r: (r.cost_usd, r.arrive))
    if objective == "fastest":
        return min(routes, key=lambda r: (r.arrive, r.cost_usd))
    if objective == "balanced":
        return min(routes, key=lambda r: r.score(usd_per_hour))
    if objective == "deadline":
        ok = [r for r in routes if deadline is None or r.arrive <= deadline]
        return min(ok, key=lambda r: r.cost_usd) if ok else None
    raise ValueError(f"unknown objective {objective!r}")
