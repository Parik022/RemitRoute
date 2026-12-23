"""Execute a planned route hop by hop, and re-route when a hop fails.

A failed hop (a rejected wire, a payout partner that is down) returns the money to the
hop's source account; fees are refunded. Without failover the transfer stops there and
the customer waits for a refund. With failover the router plans again from where the money
is, at the time the failure is known, without the operator that just failed, and carries
on. Every hop emits an event, which is what the tracking API streams.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from .graph import Graph, receiver_id
from .router import Route, _to_route, pareto_labels
from .simulator import HiddenWorld, health_key, simulate_hop
from .world import Compliance


@dataclass
class HopEvent:
    hop: int
    edge_id: str
    rail: str
    provider: str
    operator: str
    src: str
    dst: str
    ready: datetime
    start: datetime
    end: datetime
    success: bool
    amount_in: float
    amount_out: float
    ccy_in: str
    ccy_out: str
    attempt: int  # 0 = original plan, 1 = first re-route, ...


@dataclass
class Execution:
    delivered: bool
    end: datetime
    received: float  # in the receiver's currency, 0 if not delivered
    recv_ccy: str
    failovers: int
    events: list[HopEvent] = field(default_factory=list)


def replan(g: Graph, origin: str, destination: str, node: str, amount: float, t: datetime,
           rules: Compliance, send_usd: float, exclude_operators: set[str],
           choose: Callable[[list[Route]], Route | None] | None = None) -> Route | None:
    """Best route from wherever the money is now to the receiver, avoiding failed operators."""
    fg = g.filtered(send_usd, origin, destination, rules, g.corridor_nodes(origin, destination))
    if exclude_operators:
        for src, es in fg.out.items():
            fg.out[src] = [e for e in es if health_key(g, e) not in exclude_operators]
    labels = pareto_labels(fg, node, receiver_id(destination), amount, t)
    routes = [_to_route(fg, lab, amount, t, None) for lab in labels]
    if not routes:
        return None
    choose = choose or (lambda rs: min(rs, key=lambda r: (r.arrive, r.cost_usd)))
    return choose(routes)


def execute(g: Graph, hw: HiddenWorld, route: Route, depart: datetime, amount_usd: float, seed: int,
            origin: str, destination: str, rules: Compliance | None = None, max_failovers: int = 0,
            on_hop: Callable[[HopEvent], None] | None = None) -> Execution:
    """Run `route` in the simulated world. max_failovers=0 is plain execution."""
    rules = rules or Compliance()
    hw.rng = np.random.default_rng(seed)
    hops, amt, t, attempt, excluded, events = list(route.hops), route.send_amount, depart, 0, set(), []
    i = 0
    while i < len(hops):
        h = hops[i]
        e = h.edge
        o = simulate_hop(g, hw, e, amt, t, amount_usd)
        ev = HopEvent(len(events), e.id, e.kind, e.provider, health_key(g, e), e.src, e.dst, t, o.start,
                      o.arrive, o.success, amt, o.amount_out if o.success else 0.0,
                      g.nodes[e.src].currency, g.nodes[e.dst].currency, attempt)
        events.append(ev)
        if on_hop is not None:
            on_hop(ev)
        t = o.arrive
        if not o.success:
            if attempt >= max_failovers:
                return Execution(False, t, 0.0, route.recv_ccy, attempt, events)
            if ev.operator != "own-account":
                excluded.add(ev.operator)
            new = replan(g, origin, destination, e.src, amt, t, rules, route.send_usd, excluded)
            if new is None:
                return Execution(False, t, 0.0, route.recv_ccy, attempt, events)
            hops, i, attempt = list(new.hops), 0, attempt + 1
            continue
        amt = o.amount_out
        i += 1
    return Execution(True, t, amt, route.recv_ccy, attempt, events)
