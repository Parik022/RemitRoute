"""Risk-aware routing: Monte Carlo delivery times and chance-constrained route choice.

Question answered: "what is the cheapest route that arrives by my deadline with at least
90% probability?" Per-hop P90s do not add up along a path (and cut-offs make delays jump),
so we sample whole paths instead:
  1. candidates: Pareto sets under the static priors, the learned P50 and the learned P90
  2. for each candidate, forecast every hop at its planned start (HopPredictor)
  3. sample N paths: for each hop wait for its schedule, draw a delay from the learned
     distribution, draw failure from the learned failure probability
  4. on-time probability = P(delivered and arrived by the deadline); pick the cheapest
     candidate that clears the confidence level, else the most reliable one
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from .graph import Edge, Graph
from .ml.predictor import HopForecast, HopPredictor
from .router import Route, find_routes
from .world import Compliance

OWN = ("debit", "credit")


@dataclass
class RiskProfile:
    route: Route
    p_success: float
    p_on_time: float | None  # None when no deadline was given
    arrival_p50: datetime | None
    arrival_p90: datetime | None  # among delivered samples
    forecasts: list[HopForecast | None]


def _edge_forecasts(pred: HopPredictor, g: Graph, edges: list[Edge], at: datetime, amount_usd: float):
    todo = [e for e in edges if e.kind not in OWN]
    fc = pred.forecast(g, [(e, e.schedule.next_start(at), amount_usd, 1) for e in todo], at)
    return {e.id: f for e, f in zip(todo, fc)}


def candidate_routes(g: Graph, origin: str, destination: str, amount: float, depart: datetime,
                     rules: Compliance, pred: HopPredictor) -> list[Route]:
    send_usd = g.to_usd(amount, g.nodes[f"SENDER:{origin}"].currency)
    keep = g.corridor_nodes(origin, destination)
    fg = g.filtered(send_usd, origin, destination, rules, keep)
    fmap = _edge_forecasts(pred, fg, fg.edges, depart, send_usd)

    def lat(q: str):
        def f(e: Edge, start: datetime, amt: float) -> float:
            fc = fmap.get(e.id)
            if fc is None:
                return 0.0
            return fc.p50_min if q == "p50" else fc.p90_min
        return f

    seen, out = set(), []
    for latency in (None, lat("p50"), lat("p90")):
        for r in find_routes(g, origin, destination, amount, depart, rules, latency=latency):
            key = tuple(h.edge.id for h in r.hops)
            if key not in seen:
                seen.add(key)
                # always report cost and plan on the same (static) basis for comparability
                out.append(r)
    return out


def simulate_route(route: Route, forecasts: list[HopForecast | None], depart: datetime,
                   n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Returns (arrival minutes after depart, delivered flags) for n sampled executions."""
    t = np.full(n, 0.0)
    ok = np.ones(n, dtype=bool)
    base = depart
    for h, fc in zip(route.hops, forecasts):
        e = h.edge
        if fc is None:
            continue
        # wait for the schedule (vectorised for 24x7 edges)
        if not e.schedule.always_open:
            t = np.array([(e.schedule.next_start(base + timedelta(minutes=float(x))) - base).total_seconds() / 60
                          for x in t])
        lat = np.expm1(rng.normal(fc.mu, fc.sigma, n)).clip(min=0)
        t = t + lat
        if e.arrival_schedule is not None:
            t = np.array([(e.arrival_schedule.next_start(base + timedelta(minutes=float(x))) - base).total_seconds() / 60
                          for x in t])
        ok &= rng.random(n) >= fc.p_fail
    return t, ok


def profile_routes(g: Graph, routes: list[Route], depart: datetime, pred: HopPredictor,
                   deadline: datetime | None = None, n: int = 500, seed: int = 0) -> list[RiskProfile]:
    rng = np.random.default_rng(seed)
    # forecast each candidate's hops at their planned start times, in one batch
    batch, owners = [], []
    for i, r in enumerate(routes):
        for j, h in enumerate(r.hops):
            if h.edge.kind not in OWN:
                batch.append((h.edge, h.start, g.to_usd(h.amount_in, h.ccy_in), j))
                owners.append((i, j))
    fcs = pred.forecast(g, batch, depart)
    per_route: list[list[HopForecast | None]] = [[None] * len(r.hops) for r in routes]
    for (i, j), f in zip(owners, fcs):
        per_route[i][j] = f
    out = []
    for r, fc in zip(routes, per_route):
        t, ok = simulate_route(r, fc, depart, n, rng)
        p_on = None
        if deadline is not None:
            limit = (deadline - depart).total_seconds() / 60
            p_on = float(np.mean(ok & (t <= limit)))
        delivered = t[ok]
        q = (np.quantile(delivered, [0.5, 0.9]) if len(delivered) else [np.nan, np.nan])
        to_dt = (lambda m: depart + timedelta(minutes=float(m)) if np.isfinite(m) else None)
        out.append(RiskProfile(r, float(ok.mean()), p_on, to_dt(q[0]), to_dt(q[1]), fc))
    return out


def pick_chance_constrained(profiles: list[RiskProfile], confidence: float = 0.9) -> RiskProfile | None:
    if not profiles:
        return None
    ok = [p for p in profiles if p.p_on_time is not None and p.p_on_time >= confidence]
    if ok:
        return min(ok, key=lambda p: (p.route.cost_usd, -p.p_on_time))
    return max(profiles, key=lambda p: (p.p_on_time or 0.0, -p.route.cost_usd))


def route_with_deadline(g: Graph, origin: str, destination: str, amount: float, depart: datetime,
                        deadline: datetime, pred: HopPredictor, rules: Compliance | None = None,
                        confidence: float = 0.9, n: int = 500, seed: int = 0):
    rules = rules or Compliance()
    cands = candidate_routes(g, origin, destination, amount, depart, rules, pred)
    profiles = profile_routes(g, cands, depart, pred, deadline, n, seed)
    return pick_chance_constrained(profiles, confidence), profiles
