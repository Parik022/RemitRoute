"""Offline evaluation of deadline routing on the held-out months.

    python -m remitroute.ml.eval_deadline --n 1000

Each request (drawn from the same demand model, in the last two months of the simulated
year) gets a deadline. Every policy picks one route; the route is then executed in the
simulator with its hidden state (outages, lane biases, drift), using the same random
numbers for every policy so differences come from the choice alone. The router sees
operator health only from hops logged before the request.

Policies:
  static_deadline   cheapest route whose static-prior arrival meets the deadline
  ml_p50_deadline   same, but with learned P50 hop delays
  mc_90             cheapest route with >= 90% Monte Carlo on-time probability
  fastest           always the static-prior fastest route (the "safe" baseline)
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..fx import FxHistory
from ..graph import build_world_graph
from ..risk import candidate_routes, pick_chance_constrained, profile_routes
from ..router import Route, find_routes, pick
from ..simulator import HiddenWorld, _corridors, sample_request, simulate_hop
from ..world import COUNTRIES, Compliance
from .features import HealthTracker
from .predictor import HopPredictor

DEADLINES_H = [1, 3, 8, 24, 48]


def execute(g, hw, route: Route, depart: datetime, amount_usd: float, seed: int):
    hw.rng = np.random.default_rng(seed)
    amt, t = route.send_amount, depart
    for h in route.hops:
        o = simulate_hop(g, hw, h.edge, amt, t, amount_usd)
        t = o.arrive
        if not o.success:
            return False, t
        amt = o.amount_out
    return True, t


def run(data: Path, n: int, seed: int, sim_start: date, sim_days: int, test_from: date, test_days: int):
    hops = pd.read_parquet(data / "hops.parquet")
    health = HealthTracker(hops)
    pred = HopPredictor(health=health)
    fx = FxHistory()
    base = build_world_graph()
    t0 = datetime.combine(sim_start, time(0), tzinfo=timezone.utc)
    hw = HiddenWorld.generate(base, t0, t0 + timedelta(days=sim_days + 7), seed=0)
    rng = np.random.default_rng(seed)
    pairs, probs = _corridors()
    rows = []
    for i in range(n):
        day = test_from + timedelta(days=int(rng.integers(test_days)))
        req = sample_request(rng, day, pairs, probs)
        if req.origin == req.destination:
            continue
        deadline_h = int(rng.choice(DEADLINES_H))
        deadline = req.created + timedelta(hours=deadline_h)
        g = base.with_rates(fx.rates_on(day))
        amount = req.amount_usd / g.usd_per_unit[COUNTRIES[req.origin].currency]
        rules = Compliance(kyc_tier=req.kyc, blocked_edge_kinds=req.blocked)
        static = find_routes(g, req.origin, req.destination, amount, req.created, rules)
        if not static:
            continue
        cands = candidate_routes(g, req.origin, req.destination, amount, req.created, rules, pred)
        profiles = profile_routes(g, cands, req.created, pred, deadline, n=400, seed=i)
        ml50 = {tuple(h.edge.id for h in p.route.hops): p for p in profiles}
        # ML-P50 deterministic arrival per candidate = replay with learned p50 latencies
        def p50_arrival(p):
            t = req.created
            for h, fc in zip(p.route.hops, p.forecasts):
                if fc is None:
                    continue
                t = h.edge.schedule.next_start(t) + timedelta(minutes=fc.p50_min)
                if h.edge.arrival_schedule is not None:
                    t = h.edge.arrival_schedule.next_start(t)
            return t
        ok50 = [p for p in profiles if p50_arrival(p) <= deadline]
        choice = {
            "static_deadline": pick(static, "deadline", deadline=deadline) or pick(static, "fastest"),
            "ml_p50_deadline": (min(ok50, key=lambda p: p.route.cost_usd).route if ok50
                                else min(profiles, key=p50_arrival).route),
            "mc_90": pick_chance_constrained(profiles, 0.9).route,
            "fastest": pick(static, "fastest"),
        }
        for name, r in choice.items():
            ok, end = execute(g, hw, r, req.created, req.amount_usd, seed=10_000 + i)
            rows.append(dict(request=i, policy=name, deadline_h=deadline_h, amount_usd=req.amount_usd,
                             corridor=f"{req.origin}-{req.destination}", delivered=ok,
                             on_time=bool(ok and end <= deadline), cost_usd=r.cost_usd,
                             cost_pct=r.cost_pct, route=" > ".join(r.rails)))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for name, g in df.groupby("policy", sort=False):
        out[name] = dict(requests=int(len(g)), on_time=float(g.on_time.mean()),
                         failed=float(1 - g.delivered.mean()),
                         mean_cost_usd=float(g.cost_usd.mean()), mean_cost_pct=float(g.cost_pct.mean()),
                         on_time_by_deadline={int(k): float(v) for k, v in g.groupby("deadline_h").on_time.mean().items()})
    return out


def render(s: dict) -> str:
    lines = ["# Deadline routing: held-out evaluation", "",
             "Requests from the last two simulated months, each with a deadline of 1, 3, 8, 24 or 48 hours. "
             "Each policy's route is executed in the simulator with the same random numbers.", "",
             "| policy | requests | on time | failed | mean cost (USD) | mean cost (% of send) |",
             "|---|---|---|---|---|---|"]
    for k, v in s.items():
        lines.append(f"| {k} | {v['requests']} | {v['on_time']:.1%} | {v['failed']:.1%} | "
                     f"{v['mean_cost_usd']:.2f} | {v['mean_cost_pct']:.2f}% |")
    lines += ["", "## On-time rate by deadline", "", "| policy | " + " | ".join(f"{h} h" for h in DEADLINES_H) + " |",
              "|---|" + "---|" * len(DEADLINES_H)]
    for k, v in s.items():
        lines.append(f"| {k} | " + " | ".join(f"{v['on_time_by_deadline'].get(h, float('nan')):.1%}"
                                                for h in DEADLINES_H) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sim")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--report", default="reports")
    a = p.parse_args(argv)
    df = run(Path(a.data), a.n, a.seed, date(2025, 12, 12), 365, date(2026, 10, 12), 60)
    s = summarise(df)
    rep = Path(a.report)
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "deadline_eval.json").write_text(json.dumps(s, indent=1))
    (rep / "deadline_eval.md").write_text(render(s))
    print(render(s))


if __name__ == "__main__":
    main()
