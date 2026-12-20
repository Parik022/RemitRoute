"""Command-line demo: `remitroute --from US --to JP --amount 2000`."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from .graph import build_world_graph
from .router import Route, find_routes, pick
from .world import COUNTRIES, Compliance


def _fmt_td(td) -> str:
    mins = int(td.total_seconds() // 60)
    d, rem = divmod(mins, 1440)
    h, m = divmod(rem, 60)
    if d:
        return f"{d}d {h}h {m:02d}m"
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m"


def describe(route: Route, origin: str, destination: str, track: bool = True) -> str:
    otz = ZoneInfo(COUNTRIES[origin].tz)
    dtz = ZoneInfo(COUNTRIES[destination].tz)
    lines = [
        f"  {' -> '.join(route.rails)}",
        f"  delivers {route.received:,.2f} {route.recv_ccy} | cost ${route.cost_usd:,.2f} "
        f"({route.cost_pct:.2f}%) "
        f"| arrives in {_fmt_td(route.duration)} "
        f"({route.arrive.astimezone(dtz):%a %d %b %H:%M} {destination} time) | P(success) {route.success_prob:.1%}",
    ]
    if track:
        shown = [h for h in route.hops if h.edge.kind not in ("debit", "credit")]
        for i, h in enumerate(shown, 1):
            wait = f" waited {_fmt_td(h.wait)} for cut-off/business day," if h.wait.total_seconds() >= 60 else ""
            fx = f" FX @ {h.fx_rate:.4f}" if h.fx_rate else ""
            lines.append(
                f"    {i:>2}. {h.edge.src:<18} -> {h.edge.dst:<18} {h.edge.kind:<28}"
                f"{wait} start {h.start.astimezone(otz):%a %H:%M} {origin}, "
                f"fee {h.fee:,.2f} {h.ccy_in}{fx}, now {h.amount_out:,.2f} {h.ccy_out}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Find cheapest / fastest cross-border payment routes")
    p.add_argument("--from", dest="origin", default="US", choices=sorted(COUNTRIES))
    p.add_argument("--to", dest="destination", default="JP", choices=sorted(COUNTRIES))
    p.add_argument("--amount", type=float, default=2000, help="amount in the sender's currency")
    p.add_argument("--at", default=None, help="departure time, ISO 8601 with offset (default: now)")
    p.add_argument("--kyc", type=int, default=1, choices=(1, 2), help="1 basic, 2 full KYC")
    p.add_argument("--lam", type=float, default=2.0, help="how many USD one hour of speed is worth")
    p.add_argument("--all", action="store_true", help="print every Pareto route with hop tracking")
    a = p.parse_args(argv)

    depart = datetime.fromisoformat(a.at) if a.at else datetime.now(timezone.utc)
    if depart.tzinfo is None:
        depart = depart.replace(tzinfo=ZoneInfo(COUNTRIES[a.origin].tz))
    depart = depart.astimezone(timezone.utc)

    g = build_world_graph()
    routes = find_routes(g, a.origin, a.destination, a.amount, depart, Compliance(kyc_tier=a.kyc))
    ccy = COUNTRIES[a.origin].currency
    print(f"{a.amount:,.2f} {ccy} from {a.origin} to {a.destination}, departing "
          f"{depart.astimezone(ZoneInfo(COUNTRIES[a.origin].tz)):%a %d %b %Y %H:%M} {a.origin} time")
    print(f"Graph: {len(g.nodes)} nodes, {len(g.edges)} edges. Pareto-optimal routes: {len(routes)}\n")
    if not routes:
        print("No feasible route (compliance or limits).")
        return
    for name, obj in (("FASTEST", "fastest"), ("CHEAPEST", "cheapest"), (f"BEST AT ${a.lam:g}/HOUR", "balanced")):
        print(name)
        print(describe(pick(routes, obj, a.lam), a.origin, a.destination))
        print()
    if a.all:
        print("ALL PARETO ROUTES (fastest first)")
        for r in routes:
            print(describe(r, a.origin, a.destination, track=False))


if __name__ == "__main__":
    main()
