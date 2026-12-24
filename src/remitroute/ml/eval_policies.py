"""Final offline evaluation: five routing policies, an oracle, and ablations.

    python -m remitroute.ml.eval_policies --n 1500

Requests come from the demand model in the two held-out months, in time order, each with a
deadline of 1, 3, 8, 24 or 48 hours. Every policy picks a route from the same candidate
set; the route is then executed in the simulated world (hidden outages, lane biases,
drift) with the same random seed for every policy, so differences come from the choice.
Routers see operator health only from hops that finished before the request.

Policies
  static_deadline   cheapest route whose advertised-SLA arrival meets the deadline
  fastest           always the advertised fastest route (what a cautious ops team does)
  ml_p50            cheapest route whose learned-P50 arrival meets the deadline
  mc_90             cheapest route with >= 90% Monte Carlo on-time probability (LightGBM + CQR)
  remitroute        mc_90 + sliding-window Thompson health + failover re-routing
  oracle            knows the outcome of every candidate under the shared seed: cheapest
                    on-time one (upper bound for this candidate set, no failover)

Ablations (each removes one piece from remitroute or mc_90)
  mc_90_no_health      models get no live operator-health features
  mc_90_no_conformal   raw quantile model, no CQR offset
  mc_90_failover       mc_90 + failover, no bandit
  mc_90_bandit         mc_90 + bandit, no failover
  fastest_failover     always the fastest route, but with the same failover and refunds
  no_refund_retry      remitroute, but money stuck inside a failed operator is not pulled back
"""
from __future__ import annotations

import argparse
import json
import time as _time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ..bandit import OperatorHealth
from ..failover import execute
from ..fx import FxHistory
from ..graph import build_world_graph
from ..risk import candidate_routes, pick_chance_constrained, profile_routes
from ..router import pick
from ..simulator import HiddenWorld, _corridors, sample_request
from ..world import COUNTRIES, Compliance
from .features import HealthTracker
from .predictor import HopPredictor

DEADLINES_H = [1, 3, 8, 24, 48]
MAIN = ["static_deadline", "fastest", "ml_p50", "mc_90", "remitroute", "oracle"]
ABLATIONS = ["mc_90_no_health", "mc_90_no_conformal", "mc_90_failover", "mc_90_bandit", "no_refund_retry", "fastest_failover"]


def _p50_arrival(p, depart):
    t = depart
    for h, fc in zip(p.route.hops, p.forecasts):
        if fc is None:
            continue
        t = h.edge.schedule.next_start(t) + timedelta(minutes=fc.p50_min)
        if h.edge.arrival_schedule is not None:
            t = h.edge.arrival_schedule.next_start(t)
    return t


def run(data: Path, n: int, seed: int, sim_start: date, sim_days: int, test_from: date, test_days: int,
        mc_samples: int = 400, ablations: bool = True, log_every: int = 100, shard: int = 0, shards: int = 1):
    hops = pd.read_parquet(data / "hops.parquet")
    health = HealthTracker(hops)
    pred = HopPredictor(health=health)
    pred_nohealth = HopPredictor(health=HealthTracker())
    pred_noconf = HopPredictor(health=health, conformal="off")
    bandit = OperatorHealth.from_hops(hops)
    fx = FxHistory()
    base = build_world_graph()
    t0 = datetime.combine(sim_start, time(0), tzinfo=timezone.utc)
    hw = HiddenWorld.generate(base, t0, t0 + timedelta(days=sim_days + 7), seed=0)
    rng = np.random.default_rng(seed)
    pairs, probs = _corridors()
    reqs = []
    for _ in range(n):
        day = test_from + timedelta(days=int(rng.integers(test_days)))
        req = sample_request(rng, day, pairs, probs)
        if req.origin != req.destination:
            reqs.append((req, int(rng.choice(DEADLINES_H))))
    reqs.sort(key=lambda x: x[0].created)  # time order: the bandit only looks backwards
    rows, t_start = [], _time.time()
    for i, (req, deadline_h) in enumerate(reqs):
        if i % shards != shard:  # requests are independent: seeds depend only on i
            continue
        deadline = req.created + timedelta(hours=deadline_h)
        day = req.created.date()
        g = base.with_rates(fx.rates_on(min(day, date(2026, 12, 11))))
        amount = req.amount_usd / g.usd_per_unit[COUNTRIES[req.origin].currency]
        rules = Compliance(kyc_tier=req.kyc, blocked_edge_kinds=req.blocked)
        cands = candidate_routes(g, req.origin, req.destination, amount, req.created, rules, pred)
        if not cands:
            continue
        prof = profile_routes(g, cands, req.created, pred, deadline, n=mc_samples, seed=i)
        fcs = [p.forecasts for p in prof]
        prof_b = profile_routes(g, cands, req.created, pred, deadline, n=mc_samples, seed=i,
                                fail_sampler=bandit.sampler(req.created), forecasts=fcs)
        static_pick = pick(cands, "deadline", deadline=deadline) or pick(cands, "fastest")
        ok50 = [p for p in prof if _p50_arrival(p, req.created) <= deadline]
        mc = pick_chance_constrained(prof, 0.9).route
        mcb = pick_chance_constrained(prof_b, 0.9).route
        plans = {  # policy -> (route, failovers allowed)
            "static_deadline": (static_pick, 0),
            "fastest": (pick(cands, "fastest"), 0),
            "ml_p50": ((min(ok50, key=lambda p: p.route.cost_usd) if ok50
                        else min(prof, key=lambda p: _p50_arrival(p, req.created))).route, 0),
            "mc_90": (mc, 0),
            "remitroute": (mcb, 2),
        }
        if ablations:
            p_nh = profile_routes(g, cands, req.created, pred_nohealth, deadline, n=mc_samples, seed=i)
            p_nc = profile_routes(g, cands, req.created, pred_noconf, deadline, n=mc_samples, seed=i)
            plans |= {"mc_90_no_health": (pick_chance_constrained(p_nh, 0.9).route, 0),
                      "mc_90_no_conformal": (pick_chance_constrained(p_nc, 0.9).route, 0),
                      "mc_90_failover": (mc, 2),
                      "mc_90_bandit": (mcb, 0), "no_refund_retry": (mcb, 2, False),
                      "fastest_failover": (pick(cands, "fastest"), 2)}
        exec_seed = 10_000 + i
        cache = {}

        def run_plan(r, fo, refund=True):
            key = (tuple(h.edge.id for h in r.hops), fo, refund)
            if key not in cache:
                cache[key] = execute(g, hw, r, req.created, req.amount_usd, exec_seed,
                                     req.origin, req.destination, rules, max_failovers=fo, refund_retry=refund)
            return cache[key]

        # oracle: cheapest candidate that, under this seed, actually arrives on time
        outs = [(r, run_plan(r, 0)) for r in cands]
        on_time = [(r, x) for r, x in outs if x.delivered and x.end <= deadline]
        delivered = [(r, x) for r, x in outs if x.delivered]
        oracle = (min(on_time, key=lambda rx: rx[0].cost_usd) if on_time
                  else min(delivered, key=lambda rx: rx[1].end) if delivered else outs[0])[0]
        plans["oracle"] = (oracle, 0)
        for name, (r, *how) in plans.items():
            x = run_plan(r, *how)
            realised = (r.send_usd - g.to_usd(x.received, x.recv_ccy)) if x.delivered else np.nan
            rows.append(dict(request=i, policy=name, created=req.created, deadline_h=deadline_h,
                             amount_usd=req.amount_usd, corridor=f"{req.origin}-{req.destination}",
                             delivered=x.delivered, on_time=bool(x.delivered and x.end <= deadline),
                             hours=(x.end - req.created).total_seconds() / 3600, failovers=x.failovers,
                             planned_cost_usd=r.cost_usd, planned_cost_pct=r.cost_pct,
                             realised_cost_usd=realised, n_candidates=len(cands),
                             route=" > ".join(r.rails)))
        if log_every and (i + 1) % log_every == 0:
            print(f"{i + 1}/{len(reqs)} requests, {_time.time() - t_start:.0f}s", flush=True)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Per-policy rates, with 95% bootstrap intervals (resampling requests) for on-time rate
    and for the paired difference against mc_90."""
    rng = np.random.default_rng(seed)
    wide = df.pivot(index="request", columns="policy", values="on_time").astype(float)
    reqs = wide.index.to_numpy()
    boots = [rng.choice(len(reqs), len(reqs)) for _ in range(n_boot)]
    out = {}
    for name, g in df.groupby("policy", sort=False):
        col = wide[name].to_numpy()
        ci = np.quantile([col[b].mean() for b in boots], [0.025, 0.975])
        diff = col - wide["mc_90"].to_numpy()
        dci = np.quantile([diff[b].mean() for b in boots], [0.025, 0.975])
        out[name] = dict(
            requests=int(len(g)), on_time=float(g.on_time.mean()), on_time_ci=[float(ci[0]), float(ci[1])],
            vs_mc90=float(diff.mean()), vs_mc90_ci=[float(dci[0]), float(dci[1])],
            failed=float(1 - g.delivered.mean()), failover_rate=float((g.failovers > 0).mean()),
            planned_cost_usd=float(g.planned_cost_usd.mean()), planned_cost_pct=float(g.planned_cost_pct.mean()),
            realised_cost_usd=float(g.realised_cost_usd.mean()),
            mean_hours_delivered=float(g.loc[g.delivered, "hours"].mean()),
            on_time_by_deadline={int(k): float(v) for k, v in g.groupby("deadline_h").on_time.mean().items()})
    return out


def render(s: dict, meta: dict) -> str:
    def row(k, v):
        return (f"| {k} | {v['on_time']:.1%} ({v['on_time_ci'][0]:.1%} to {v['on_time_ci'][1]:.1%}) | "
                f"{v['vs_mc90']:+.1%} ({v['vs_mc90_ci'][0]:+.1%} to {v['vs_mc90_ci'][1]:+.1%}) | {v['failed']:.1%} | {v['failover_rate']:.1%} | "
                f"${v['planned_cost_usd']:.2f} ({v['planned_cost_pct']:.2f}%) | {v['mean_hours_delivered']:.1f} |")

    head = ["| policy | on time (95% CI) | vs mc_90 | failed | re-routed | mean cost | mean hours |",
            "|---|---|---|---|---|---|---|"]
    lines = ["# Routing policies: held-out evaluation", "",
             f"{meta['requests']} requests from the last two simulated months (in time order), each with a "
             "deadline of 1, 3, 8, 24 or 48 hours. All policies choose from the same candidate set and are "
             "executed in the simulated world with the same seed. Intervals are 95% bootstrap over requests; "
             "'vs mc_90' is the paired difference in on-time rate, with its 95% interval.", "",
             "## Main policies", "", *head]
    lines += [row(k, s[k]) for k in MAIN if k in s]
    if any(k in s for k in ABLATIONS):
        lines += ["", "## Ablations", "", *head]
        lines += [row(k, s[k]) for k in ["mc_90", "remitroute", *ABLATIONS] if k in s]
    lines += ["", "## On-time rate by deadline", "",
              "| policy | " + " | ".join(f"{h} h" for h in DEADLINES_H) + " |",
              "|---|" + "---|" * len(DEADLINES_H)]
    for k in [*MAIN, *ABLATIONS]:
        if k in s:
            lines.append(f"| {k} | " + " | ".join(f"{s[k]['on_time_by_deadline'].get(h, float('nan')):.1%}"
                                                    for h in DEADLINES_H) + " |")
    lines += ["", f"Run time {meta['seconds']:.0f} s, {meta['mc_samples']} Monte Carlo paths per candidate."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sim")
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--seed", type=int, default=321)
    p.add_argument("--mc", type=int, default=400)
    p.add_argument("--jobs", type=int, default=1, help="parallel processes; results do not depend on it")
    p.add_argument("--no-ablations", action="store_true")
    p.add_argument("--report", default="reports")
    p.add_argument("--render-only", action="store_true", help="re-render the report from policy_eval.json")
    a = p.parse_args(argv)
    if a.render_only:
        d = json.loads((Path(a.report) / "policy_eval.json").read_text())
        (Path(a.report) / "policy_eval.md").write_text(render(d["policies"], d["meta"]))
        return
    t = _time.time()
    args = (Path(a.data), a.n, a.seed, date(2025, 12, 12), 365, date(2026, 10, 12), 60, a.mc, not a.no_ablations, 100)
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
            parts = [ex.submit(run, *args, k, a.jobs) for k in range(a.jobs)]
            df = pd.concat([p.result() for p in parts]).sort_values("request", kind="stable", ignore_index=True)
    else:
        df = run(*args)
    s = summarise(df)
    meta = dict(requests=int(df.request.nunique()), seconds=_time.time() - t, mc_samples=a.mc)
    rep = Path(a.report)
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "policy_eval.json").write_text(json.dumps(dict(meta=meta, policies=s), indent=1))
    df.to_csv(rep / "policy_eval_rows.csv.gz", index=False)
    (rep / "policy_eval.md").write_text(render(s, meta))
    print(render(s, meta))


if __name__ == "__main__":
    main()
