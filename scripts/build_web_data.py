"""Precompute the engine's answers for the static web demo (web/).

    python scripts/build_web_data.py            # needs data/sim and models/ (see README)

For every ordered pair of the 16 countries, six amounts (USD 100 to 100,000 in the
sender's currency; the page recomputes fees exactly for any typed amount and borrows
on-time odds from the neighbouring amounts) and two departure times (Monday 15:00 and Friday 18:00 sender local, in
the week of 11 Jan 2027), it runs the real router, the learned hop models and the Monte
Carlo simulation, and writes one JSON file per sending country to web/data/.

Live operator health is taken from the same weekday and hour of the last logged week, so
the demo shows a normal week (no outage in progress).
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from remitroute.fx import FxHistory
from remitroute.graph import build_world_graph
from remitroute.ml.features import HealthTracker
from remitroute.ml.predictor import HopPredictor
from remitroute.risk import candidate_routes, profile_routes, simulate_route
from remitroute.world import COUNTRIES, MTOS, Compliance

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "data"
AMOUNTS_USD = [100, 500, 2000, 5000, 20000, 100000]  # the page interpolates between these
PRESETS_USD = [500, 2000, 20000]
DEPARTS = {"mon": (date(2027, 1, 11), 15), "fri": (date(2027, 1, 15), 18)}
GRID_H = [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72, 96, 120, 168]
LOG_WEEK_MONDAY = date(2026, 11, 30)  # Monday of the last full logged week
OWN = ("debit", "credit")


class DemoPredictor(HopPredictor):
    """Same models; health looked up at the matching time of the last logged week."""

    def forecast(self, g, hops, now):
        local = now
        delta_days = (local.date() - date(2027, 1, 11)).days % 7
        mapped = datetime.combine(LOG_WEEK_MONDAY + timedelta(days=delta_days), local.timetz())
        return super().forecast(g, hops, mapped)


def node_view(g, nid: str) -> list:
    n = g.nodes[nid]
    return [nid, n.kind, n.country or "", n.label]


def main() -> None:
    hops = pd.read_parquet(ROOT / "data" / "sim" / "hops.parquet")
    pred = DemoPredictor(health=HealthTracker(hops))
    fx = FxHistory()
    base = build_world_graph()
    g = base.with_rates(fx.rates_on(date(2026, 12, 11)))
    OUT.mkdir(parents=True, exist_ok=True)
    rules = Compliance(kyc_tier=2)
    total = 0
    for o in COUNTRIES:
        per_origin = {}
        oz = ZoneInfo(COUNTRIES[o].tz)
        for d in COUNTRIES:
            if d == o:
                continue
            for amt_usd in AMOUNTS_USD:
                amount = amt_usd / g.usd_per_unit[COUNTRIES[o].currency]
                for dk, (day, hour) in DEPARTS.items():
                    depart = datetime(day.year, day.month, day.day, hour, tzinfo=oz).astimezone(timezone.utc)
                    cands = candidate_routes(g, o, d, amount, depart, rules, pred)
                    profiles = profile_routes(g, cands, depart, pred, None, n=600, seed=total)
                    rng = np.random.default_rng(total)
                    routes = []
                    for p in profiles:
                        t, ok = simulate_route(p.route, p.forecasts, depart, 1500, rng)
                        cdf = [round(float(np.mean(ok & (t <= h * 60))), 3) for h in GRID_H]
                        hop_rows = []
                        for h, fc in zip(p.route.hops, p.forecasts):
                            if h.edge.kind in OWN:
                                continue
                            hop_rows.append([
                                h.edge.src, h.edge.dst, h.edge.kind, h.edge.provider,
                                round((h.ready - depart).total_seconds() / 60, 1),
                                round((h.start - depart).total_seconds() / 60, 1),
                                round((h.arrive - depart).total_seconds() / 60, 1),
                                round(g.to_usd(h.fee, h.ccy_in), 2),
                                round(h.fx_rate, 6) if h.fx_rate else None,
                                round(h.amount_out, 2), h.ccy_out,
                                round(fc.p50_min, 1) if fc else 0, round(fc.p90_min, 1) if fc else 0,
                                round(fc.p_fail, 4) if fc else 0,
                                h.edge.fixed_fee_usd, h.edge.pct_fee,
                                h.edge.max_amount_usd if h.edge.max_amount_usd < 1e18 else None,
                            ])
                        routes.append(dict(
                            rails=p.route.rails, cost=round(p.route.cost_usd, 2), pct=round(p.route.cost_pct, 2),
                            recv=round(p.route.received, 2), ccy=p.route.recv_ccy,
                            plan=round(p.route.duration.total_seconds() / 60, 1),
                            ps=round(p.p_success, 3),
                            p50=round((p.arrival_p50 - depart).total_seconds() / 60, 1) if p.arrival_p50 else None,
                            p90=round((p.arrival_p90 - depart).total_seconds() / 60, 1) if p.arrival_p90 else None,
                            cdf=cdf, hops=hop_rows))
                    routes.sort(key=lambda r: r["cost"])
                    per_origin[f"{d}|{amt_usd}|{dk}"] = dict(
                        amount=round(amount, 2), depart=depart.isoformat(), routes=routes)
                    total += 1
        (OUT / f"{o}.json").write_text(json.dumps(per_origin, separators=(",", ":")))
        print(o, "done", total, flush=True)

    nodes = {nid: node_view(g, nid) for nid in g.nodes}
    meta = dict(
        grid_h=GRID_H, amounts_usd=AMOUNTS_USD, presets_usd=PRESETS_USD,
        usd_per_unit={k: v for k, v in g.usd_per_unit.items()},
        caps={c.code: c.outbound_cap_usd for c in COUNTRIES.values() if c.outbound_cap_usd},
        departs={k: f"{['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][v[0].weekday()]} {v[0]:%d %b %Y}, {v[1]}:00"
                 for k, v in DEPARTS.items()},
        countries={c.code: dict(name=c.name, ccy=c.currency, lat=c.lat, lon=c.lon, hub=c.hub, tz=c.tz,
                                instant=c.instant_rail.name, batch=c.batch_rail.name)
                   for c in COUNTRIES.values()},
        mtos=[m.name for m in MTOS], nodes=nodes,
        fx_date="2026-12-11",
    )
    (OUT / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))


if __name__ == "__main__":
    main()
