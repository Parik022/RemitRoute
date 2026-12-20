"""Transfer simulator with hidden dynamics the router cannot see.

The router plans with static priors (p50 latency, success_prob). Reality, as simulated
here, adds:
  * outages: each operator (an MTO, a bank's wire desk, a domestic rail in one country,
    a stablecoin ramp) goes down at random times for random lengths; during an outage
    hops fail far more often and run several times slower
  * drift: each operator's success rate wanders week by week
  * congestion: hops that start close to a cut-off, or the day before a holiday, are slower
  * weekends: MTO book transfers are slower (thin compliance staffing)
  * compliance holds: larger MTO transfers are sometimes held for hours
  * heavy-tailed latency: lognormal around the configured p50 / p90
  * systematic bias: every (rail, from-country, to-country) has its own hidden latency
    multiplier, every operator its own hidden failure offset, MTOs and ramps slow down
    overnight local time and with larger amounts (more screening). The configured p50 is
    the advertised SLA; reality differs in ways only data can reveal.
Hidden state is written to the logs in `hidden_*` columns for analysis only; models must
never train on them.

The logging policy is epsilon-greedy over each customer's Pareto set and records its
propensity, so new routing policies can be evaluated offline (inverse propensity /
doubly robust estimators) later.
"""
from __future__ import annotations

import argparse
import math
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .fx import FxHistory
from .graph import Edge, Graph, build_world_graph
from .router import Route, find_routes
from .schedule import _holiday_calendar
from .world import COUNTRIES, MTOS, Compliance

Z90 = 1.2815515655446004

# Relative remittance volume per corridor (rough shape of real flows; US->JP is the demo
# story). Every other ordered pair gets a small background weight.
CORRIDOR_WEIGHTS: dict[tuple[str, str], float] = {
    ("US", "MX"): 10, ("US", "IN"): 8, ("AE", "IN"): 8, ("US", "PH"): 5, ("GB", "IN"): 4,
    ("US", "JP"): 3, ("SG", "PH"): 3, ("AE", "PH"): 3, ("US", "NG"): 3, ("GB", "NG"): 3,
    ("CA", "IN"): 3, ("DE", "ES"): 2, ("GB", "KE"): 2, ("US", "BR"): 2, ("AU", "IN"): 2,
    ("ZA", "KE"): 1, ("JP", "PH"): 1, ("ES", "BR"): 1, ("DE", "IN"): 1, ("US", "KE"): 1,
    ("IN", "IN"): 2, ("US", "US"): 1, ("GB", "GB"): 1,
}
BACKGROUND_WEIGHT = 0.08


def health_key(g: Graph, e: Edge) -> str:
    """Which hidden operator state governs this edge."""
    if e.kind in ("debit", "credit"):
        return "own-account"
    if "MTO" in e.provider or e.provider == "ramp":
        return e.provider
    if e.kind == "SWIFT":
        return f"SWIFT:{e.provider}"
    return f"{e.kind}:{g.nodes[e.src].country}"


@dataclass
class Outage:
    start: datetime
    end: datetime
    fail_prob: float
    slowdown: float


@dataclass
class HiddenWorld:
    """All the state the router never sees."""

    start: datetime
    end: datetime
    rng: np.random.Generator
    seed: int = 0
    outages: dict[str, list[Outage]] = field(default_factory=dict)
    drift: dict[str, np.ndarray] = field(default_factory=dict)  # weekly logit offsets
    fail_offset: dict[str, float] = field(default_factory=dict)  # static logit offset per operator
    lane_bias: dict[tuple[str, str, str], float] = field(default_factory=dict)  # latency multiplier

    def lane(self, kind: str, a: str, b: str) -> float:
        k = (kind, a, b)
        if k not in self.lane_bias:
            # derived from a hash so it does not depend on the order lanes are first seen
            r = np.random.default_rng([zlib.crc32("|".join(k).encode()), self.seed])
            self.lane_bias[k] = float(r.lognormal(0, 0.5))
        return self.lane_bias[k]

    OUTAGES_PER_30D = {"mto": 2.0, "ramp": 3.0, "swift": 1.0, "rail": 0.4}

    @classmethod
    def generate(cls, g: Graph, start: datetime, end: datetime, seed: int) -> "HiddenWorld":
        rng = np.random.default_rng(seed)
        hw = cls(start, end, rng, seed)
        days = (end - start).total_seconds() / 86400
        weeks = int(days // 7) + 2
        for key in sorted({health_key(g, e) for e in g.edges}):
            if key == "own-account":
                continue
            kind = ("mto" if "MTO" in key else "ramp" if key == "ramp"
                    else "swift" if key.startswith("SWIFT") else "rail")
            n = rng.poisson(cls.OUTAGES_PER_30D[kind] * days / 30)
            outs = []
            for s in np.sort(rng.uniform(0, days, n)):
                t0 = start + timedelta(days=float(s))
                dur = float(rng.lognormal(math.log(90), 1.0))  # minutes, median 1.5 h
                outs.append(Outage(t0, t0 + timedelta(minutes=dur),
                                   fail_prob=float(rng.uniform(0.3, 0.95)),
                                   slowdown=float(rng.uniform(3, 10))))
            hw.outages[key] = outs
            hw.drift[key] = np.cumsum(rng.normal(0, 0.08, weeks))
            hw.fail_offset[key] = float(rng.normal(0, 0.5))
        return hw

    def outage_at(self, key: str, t: datetime) -> Outage | None:
        for o in self.outages.get(key, ()):
            if o.start <= t < o.end:
                return o
            if o.start > t:
                break
        return None

    def drift_at(self, key: str, t: datetime) -> float:
        d = self.drift.get(key)
        if d is None:
            return 0.0
        w = int((t - self.start).total_seconds() // (7 * 86400))
        return float(d[min(max(w, 0), len(d) - 1)])


def _minutes_to_cutoff(e: Edge, start: datetime) -> float | None:
    s = e.schedule
    if s.always_open or s.cutoff_hour >= 24:
        return None
    local = start.astimezone(ZoneInfo(s.tz))
    cutoff = datetime.combine(local.date(), time(s.cutoff_hour), tzinfo=ZoneInfo(s.tz))
    return (cutoff - local).total_seconds() / 60


def _is_pre_holiday(country: str | None, start: datetime, tz: str) -> bool:
    if not country:
        return False
    nxt = start.astimezone(ZoneInfo(tz)).date() + timedelta(days=1)
    return nxt in _holiday_calendar(country)


@dataclass
class HopOutcome:
    start: datetime
    arrive: datetime
    latency_min: float
    success: bool
    amount_out: float
    hidden_outage: bool
    hidden_fail_prob: float
    hidden_slowdown: float
    hidden_hold_min: float


def simulate_hop(g: Graph, hw: HiddenWorld, e: Edge, amount: float, ready: datetime,
                 amount_usd: float) -> HopOutcome:
    rng = hw.rng
    start = e.schedule.next_start(ready)
    key = health_key(g, e)
    slow, hold = 1.0, 0.0
    # base latency: lognormal with the configured p50 / p90
    if e.p50_min > 0:
        sigma = math.log(max(e.p90_min, e.p50_min * 1.01) / e.p50_min) / Z90
        lat = float(rng.lognormal(math.log(e.p50_min), sigma))
    else:
        lat = 0.0
    src_c = g.nodes[e.src].country or "GLOBAL"
    dst_c = g.nodes[e.dst].country or "GLOBAL"
    slow *= hw.lane(e.kind, src_c, dst_c)
    if "book transfer" in e.kind or "USDC" in e.kind:
        local_h = start.astimezone(ZoneInfo(e.schedule.tz)).hour
        if local_h < 6:
            slow *= 1.8  # overnight: thin operations and compliance staffing
        slow *= 1 + 0.25 * max(0.0, math.log10(max(amount_usd, 1) / 200))
    mtc = _minutes_to_cutoff(e, start)
    if mtc is not None and mtc < 90:
        slow *= float(rng.uniform(1.3, 2.5))
    if _is_pre_holiday(g.nodes[e.src].country, start, e.schedule.tz) and not e.schedule.always_open:
        slow *= 1.3
    weekend = start.astimezone(ZoneInfo(e.schedule.tz)).weekday() >= 5
    if "book transfer" in e.kind:
        if weekend:
            slow *= 1.6
        p_hold = (0.04 if amount_usd > 3000 else 0.0) + (0.08 if amount_usd > 10_000 else 0.0)
        if weekend:
            p_hold *= 1.5
        if rng.random() < p_hold:
            hold = float(rng.lognormal(math.log(360), 0.8))
    p_fail = 1.0 - e.success_prob
    out = hw.outage_at(key, start) if key != "own-account" else None
    if key != "own-account":
        logit = math.log(p_fail / (1 - p_fail)) + hw.drift_at(key, start) + hw.fail_offset.get(key, 0.0)
        p_fail = 1 / (1 + math.exp(-logit))
    if out is not None:
        p_fail = 1 - (1 - p_fail) * (1 - out.fail_prob)
        slow *= out.slowdown
    lat = lat * slow + hold
    r = g.traverse(e, amount, ready, lat)
    assert r is not None
    success = bool(rng.random() >= p_fail)
    return HopOutcome(r.start, r.arrive, lat, success, r.amount_out, out is not None, p_fail, slow, hold)


# ---------------------------------------------------------------------------
# Demand and the logging policy
# ---------------------------------------------------------------------------

def _corridors() -> tuple[list[tuple[str, str]], np.ndarray]:
    pairs, w = [], []
    for a in COUNTRIES:
        for b in COUNTRIES:
            if a == b and (a, b) not in CORRIDOR_WEIGHTS:
                continue
            pairs.append((a, b))
            w.append(CORRIDOR_WEIGHTS.get((a, b), BACKGROUND_WEIGHT))
    p = np.array(w, dtype=float)
    return pairs, p / p.sum()


_HOUR_WEIGHTS = np.array([1, 0.5, 0.3, 0.3, 0.3, 0.5, 1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 5, 3, 2], float)
_HOUR_P = _HOUR_WEIGHTS / _HOUR_WEIGHTS.sum()


@dataclass
class Request:
    created: datetime
    origin: str
    destination: str
    amount_usd: float
    kyc: int
    lam: float  # USD per hour of speed this customer would pay
    blocked: set[str]


def sample_request(rng: np.random.Generator, day: date, pairs, probs) -> Request:
    o, d = pairs[rng.choice(len(pairs), p=probs)]
    tz = ZoneInfo(COUNTRIES[o].tz)
    hour = int(rng.choice(24, p=_HOUR_P))
    local = datetime.combine(day, time(hour, int(rng.integers(60)), int(rng.integers(60))), tzinfo=tz)
    amount = float(np.clip(rng.lognormal(math.log(350), 1.1), 20, 250_000))
    kyc = 2 if amount > 3000 or rng.random() < 0.35 else 1
    blocked = {f"{m.name} book transfer" for m in MTOS if rng.random() > 0.65}
    if kyc == 1 or rng.random() > 0.35:
        blocked |= {"USDC on-ramp"}
    lam = float(rng.lognormal(0, 1.2))
    return Request(local.astimezone(timezone.utc), o, d, amount, kyc, lam, blocked)


def logging_policy(routes: list[Route], lam: float, rng: np.random.Generator,
                   epsilon: float = 0.15) -> tuple[int, float]:
    """Epsilon-greedy on the customer's own trade-off. Returns (index, propensity)."""
    n = len(routes)
    best = min(range(n), key=lambda i: routes[i].score(lam))
    i = int(rng.integers(n)) if rng.random() < epsilon else best
    prop = (1 - epsilon) * (i == best) + epsilon / n
    return i, prop


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def simulate(start: date, days: int, per_day: int, seed: int = 0, fx: FxHistory | None = None):
    import pandas as pd

    fx = fx or FxHistory()
    base = build_world_graph()
    t0 = datetime.combine(start, time(0), tzinfo=timezone.utc)
    hw = HiddenWorld.generate(base, t0, t0 + timedelta(days=days + 7), seed)
    rng = np.random.default_rng(seed + 1)
    pairs, probs = _corridors()
    transfers, hops = [], []
    tid = 0
    for k in range(days):
        day = start + timedelta(days=k)
        g = base.with_rates(fx.rates_on(day))
        for _ in range(rng.poisson(per_day)):
            req = sample_request(rng, day, pairs, probs)
            ccy = COUNTRIES[req.origin].currency
            amount = req.amount_usd / g.usd_per_unit[ccy]
            rules = Compliance(kyc_tier=req.kyc, blocked_edge_kinds=req.blocked)
            routes = find_routes(g, req.origin, req.destination, amount, req.created, rules)
            rec = dict(transfer_id=tid, created=req.created, origin=req.origin,
                       destination=req.destination, amount_usd=req.amount_usd, kyc=req.kyc,
                       lam=req.lam, n_candidates=len(routes))
            tid += 1
            if not routes:
                transfers.append(rec | dict(status="no_route"))
                continue
            idx, prop = logging_policy(routes, req.lam, rng)
            plan = routes[idx]
            amt, t, ok, failed_hop = amount, req.created, True, None
            for j, h in enumerate(plan.hops):
                e = h.edge
                o = simulate_hop(g, hw, e, amt, t, req.amount_usd)
                hops.append(dict(
                    transfer_id=rec["transfer_id"], hop=j, edge_id=e.id, kind=e.kind,
                    provider=e.provider, operator=health_key(g, e),
                    src_country=g.nodes[e.src].country or "GLOBAL",
                    dst_country=g.nodes[e.dst].country or "GLOBAL",
                    src_ccy=g.nodes[e.src].currency, dst_ccy=g.nodes[e.dst].currency,
                    ready=t, start=o.start, end=o.arrive,
                    wait_min=(o.start - t).total_seconds() / 60, latency_min=o.latency_min,
                    planned_p50_min=e.p50_min, planned_p90_min=e.p90_min,
                    prior_success=e.success_prob, amount_usd=g.to_usd(amt, g.nodes[e.src].currency),
                    always_open=e.schedule.always_open, success=o.success,
                    hidden_outage=o.hidden_outage, hidden_fail_prob=o.hidden_fail_prob,
                    hidden_slowdown=o.hidden_slowdown, hidden_hold_min=o.hidden_hold_min,
                ))
                t = o.arrive
                if not o.success:
                    ok, failed_hop = False, j
                    break
                amt = o.amount_out
            transfers.append(rec | dict(
                status="delivered" if ok else "failed", chosen=idx, propensity=prop,
                route=" > ".join(plan.rails), n_hops=len(plan.hops),
                planned_cost_usd=plan.cost_usd, planned_arrive=plan.arrive,
                planned_minutes=plan.duration.total_seconds() / 60,
                actual_end=t, actual_minutes=(t - req.created).total_seconds() / 60,
                delivered_usd=g.to_usd(amt, plan.recv_ccy) if ok else 0.0,
                failed_hop=failed_hop,
            ))
    return pd.DataFrame(transfers), pd.DataFrame(hops), hw


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate synthetic transfers with hop-level logs")
    p.add_argument("--start", default="2025-12-12", help="first day (FX data ends 2026-12-11)")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--per-day", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/sim")
    a = p.parse_args(argv)
    tr, hp, hw = simulate(date.fromisoformat(a.start), a.days, a.per_day, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr.to_parquet(out / "transfers.parquet", index=False)
    hp.to_parquet(out / "hops.parquet", index=False)
    n_out = sum(len(v) for v in hw.outages.values())
    print(f"{len(tr):,} transfers, {len(hp):,} hops, {n_out} hidden outages -> {out}/")
    print(tr["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
