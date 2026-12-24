"""Execute a planned route hop by hop, and re-route when a hop fails.

A failed hop (a rejected wire, a payout partner that is down) returns the money to the
hop's source account; fees are refunded. Without failover the transfer stops there and
the customer waits for a refund. With failover the router plans again from where the money
is, at the time the failure is known, without the operator that just failed, and carries
on. If there is no way forward from there (money inside an operator's own pool can only
leave through that operator), the operator reverses the transfer: the original amount goes
back to the sender's bank after REFUND_MINUTES and the router retries from the bank. The
reversal time is an assumption, not calibrated data. Every hop emits an event, which is what the tracking API streams.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

import numpy as np

from .graph import Graph, receiver_id
from .router import Route, _to_route, pareto_labels
from .simulator import HiddenWorld, health_key, simulate_hop
from .world import Compliance

REFUND = "refund"  # rail name of a reversal event
REFUND_MINUTES = float(os.environ.get("REMITROUTE_REFUND_MINUTES", "60"))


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
    fee: float = 0.0  # in ccy_in, already inside amount_in - amount_out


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


def next_plan(g: Graph, origin: str, destination: str, node: str, amount: float, t: datetime,
              rules: Compliance, send_usd: float, exclude_operators: set[str], bank: str,
              bank_amount: float, refund_retry: bool = True) -> tuple[Route | None, datetime | None]:
    """What to do after a failure at `node`: (new route, None) from there, or
    (new route from the sender's bank, refund time) if the money has to come back first.
    The route is None when nothing is left to try."""
    new = replan(g, origin, destination, node, amount, t, rules, send_usd, exclude_operators)
    if new is not None or not refund_retry or node == bank:
        return new, None
    back = t + timedelta(minutes=REFUND_MINUTES)
    return replan(g, origin, destination, bank, bank_amount, back, rules, send_usd, exclude_operators), back


def execute(g: Graph, hw: HiddenWorld, route: Route, depart: datetime, amount_usd: float, seed: int,
            origin: str, destination: str, rules: Compliance | None = None, max_failovers: int = 0,
            refund_retry: bool = True, on_hop: Callable[[HopEvent], None] | None = None) -> Execution:
    """Run `route` in the simulated world. max_failovers=0 is plain execution."""
    rules = rules or Compliance()
    hw.rng = np.random.default_rng(seed)
    hops, amt, t, attempt, excluded, events = list(route.hops), route.send_amount, depart, 0, set(), []
    # the sender's own bank account: where a reversal returns the money
    first = hops[0]
    bank, bank_amt = ((first.edge.dst, first.amount_out) if first.edge.kind == "debit"
                      else (first.edge.src, first.amount_in))
    i = 0
    while i < len(hops):
        h = hops[i]
        e = h.edge
        o = simulate_hop(g, hw, e, amt, t, amount_usd)
        ev = HopEvent(len(events), e.id, e.kind, e.provider, health_key(g, e), e.src, e.dst, t, o.start,
                      o.arrive, o.success, amt, o.amount_out if o.success else 0.0,
                      g.nodes[e.src].currency, g.nodes[e.dst].currency, attempt,
                      e.fixed_fee_usd / g.usd_per_unit[g.nodes[e.src].currency] + e.pct_fee * amt if o.success else 0.0)
        events.append(ev)
        if on_hop is not None:
            on_hop(ev)
        t = o.arrive
        if not o.success:
            if attempt >= max_failovers:
                return Execution(False, t, 0.0, route.recv_ccy, attempt, events)
            if ev.operator != "own-account":
                excluded.add(ev.operator)
            new, back = next_plan(g, origin, destination, e.src, amt, t, rules, route.send_usd, excluded,
                                  bank, bank_amt, refund_retry)
            if new is None:
                return Execution(False, t, 0.0, route.recv_ccy, attempt, events)
            if back is not None:
                rev = HopEvent(len(events), f"{e.src}->{bank}[{REFUND}]", REFUND, e.provider, "own-account", e.src,
                               bank, t, t, back, True, amt, bank_amt, g.nodes[e.src].currency,
                               g.nodes[bank].currency, attempt)
                events.append(rev)
                if on_hop is not None:
                    on_hop(rev)
                amt, t = bank_amt, back
            hops, i, attempt = list(new.hops), 0, attempt + 1
            continue
        amt = o.amount_out
        i += 1
    return Execution(True, t, amt, route.recv_ccy, attempt, events)
