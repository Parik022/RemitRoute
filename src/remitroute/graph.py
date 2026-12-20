"""The payment graph: nodes are (institution, currency) accounts, edges are hops.

An edge transforms (amount, time) at its source into (amount, time) at its target:
  * time: wait for the edge's schedule (cut-offs, weekends, holidays), then add latency
  * amount: deduct fixed + percentage fees, then convert currency with an FX margin
Both maps are monotone, which is what makes the Pareto label-setting search exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .calibration import MTO_SEGMENT, Price, default_costs
from .schedule import Schedule
from .world import (COUNTRIES, MTOS, STABLECOIN, SWIFT, USD_PER_UNIT, Compliance, Country)


@dataclass(frozen=True)
class Node:
    id: str
    kind: str  # sender | bank | mto | stablecoin | receiver
    country: str | None
    currency: str
    label: str


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kind: str  # rail or product name, e.g. "SWIFT", "FedNow", "MTO-Alpha FX"
    provider: str
    schedule: Schedule
    p50_min: float
    p90_min: float
    fixed_fee_usd: float = 0.0
    pct_fee: float = 0.0
    fx_margin: float = 0.0
    success_prob: float = 0.995
    max_amount_usd: float = float("inf")
    min_kyc_tier: int = 1
    # Optional: the receiving side only credits during its own hours (e.g. a wire that
    # lands at night is credited next business morning). Keeps the hop FIFO.
    arrival_schedule: Schedule | None = None

    @property
    def id(self) -> str:
        return f"{self.src}->{self.dst}[{self.kind}]"


@dataclass
class HopResult:
    start: datetime
    arrive: datetime
    amount_out: float
    fee: float  # in source currency
    fx_rate: float | None  # effective rate applied (dst units per src unit), None if same currency


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    out: dict[str, list[Edge]] = field(default_factory=dict)
    usd_per_unit: dict[str, float] = field(default_factory=lambda: dict(USD_PER_UNIT))

    def add_node(self, node: Node) -> None:
        self.nodes.setdefault(node.id, node)
        self.out.setdefault(node.id, [])

    def add_edge(self, edge: Edge) -> None:
        assert edge.src in self.nodes and edge.dst in self.nodes, edge
        self.out[edge.src].append(edge)

    @property
    def edges(self) -> list[Edge]:
        return [e for es in self.out.values() for e in es]

    def to_usd(self, amount: float, currency: str) -> float:
        return amount * self.usd_per_unit[currency]

    def traverse(self, edge: Edge, amount: float, t: datetime, latency_min: float | None = None) -> HopResult | None:
        """Apply one hop. Returns None if fees eat the whole amount."""
        src_ccy = self.nodes[edge.src].currency
        dst_ccy = self.nodes[edge.dst].currency
        fee = edge.fixed_fee_usd / self.usd_per_unit[src_ccy] + edge.pct_fee * amount
        net = amount - fee
        if net <= 0:
            return None
        rate = None
        if src_ccy != dst_ccy:
            rate = self.usd_per_unit[src_ccy] / self.usd_per_unit[dst_ccy] * (1.0 - edge.fx_margin)
            net *= rate
        start = edge.schedule.next_start(t)
        lat = edge.p50_min if latency_min is None else latency_min
        arrive = start + timedelta(minutes=lat)
        if edge.arrival_schedule is not None:
            arrive = edge.arrival_schedule.next_start(arrive)
        return HopResult(start, arrive, net, fee, rate)

    def with_rates(self, usd_per_unit: dict[str, float]) -> "Graph":
        """Same topology, different FX fixings (shares nodes and edges)."""
        return Graph(nodes=self.nodes, out=self.out, usd_per_unit=usd_per_unit)

    def corridor_nodes(self, origin: str, destination: str) -> set[str]:
        """Nodes a transfer between two countries may legally pass through.

        Third countries appear only as SWIFT correspondents (hub banks) and through the
        global USDC node. Local accounts and MTO pools in a third country are excluded:
        the sender has no account there, so a route like "MTO-Beta pays out to an Indian
        bank, which then pays MTO-Gamma" is not available to them (the unrestricted
        search does find such chains, and they can be faster). This also cuts the search
        to about a fifth of the graph.
        """
        keep = set()
        for n in self.nodes.values():
            if n.country in (origin, destination) or n.kind == "stablecoin" or n.id.startswith("CORR:"):
                keep.add(n.id)
            elif n.kind == "bank" and n.id.startswith("BANK1:") and COUNTRIES[n.country].hub:
                keep.add(n.id)
        return keep

    def filtered(self, send_amount_usd: float, origin: str, destination: str, rules: Compliance,
                 keep: set[str] | None = None) -> "Graph":
        """Copy of the graph without edges that break hard constraints for this transfer."""
        nodes = self.nodes if keep is None else {k: v for k, v in self.nodes.items() if k in keep}
        g = Graph(nodes=nodes, out={n: [] for n in nodes}, usd_per_unit=self.usd_per_unit)
        if (origin, destination) in rules.blocked_corridors:
            return g
        cap = COUNTRIES[origin].outbound_cap_usd if origin in COUNTRIES else None
        if cap is not None and send_amount_usd > cap and origin != destination:
            return g
        for e in self.edges:
            if keep is not None and (e.src not in keep or e.dst not in keep):
                continue
            if e.max_amount_usd < send_amount_usd or e.min_kyc_tier > rules.kyc_tier:
                continue
            if e.kind in rules.blocked_edge_kinds:
                continue
            g.out[e.src].append(e)
        return g


# ---------------------------------------------------------------------------
# Builder for the simulated world
# ---------------------------------------------------------------------------

def sender_id(cc: str) -> str:
    return f"SENDER:{cc}"


def receiver_id(cc: str) -> str:
    return f"RECEIVER:{cc}"


def _bank_id(cc: str, i: int) -> str:
    return f"BANK{i}:{cc}"


def _instant_schedule(c: Country) -> Schedule:
    return Schedule(c.code, c.tz, always_open=True)


def _business_schedule(c: Country, open_h: int, cutoff_h: int) -> Schedule:
    return Schedule(c.code, c.tz, always_open=False, open_hour=open_h, cutoff_hour=cutoff_h, weekend=c.weekend)


def _domestic_edges(c: Country, src: str, dst: str, provider: str) -> list[Edge]:
    ir, br = c.instant_rail, c.batch_rail
    return [
        Edge(src, dst, ir.name, provider, _instant_schedule(c), ir.p50_min, ir.p90_min,
             fixed_fee_usd=ir.fixed_fee_usd, success_prob=0.998),
        Edge(src, dst, br.name, provider, _business_schedule(c, br.open_hour, br.cutoff_hour),
             br.p50_min, br.p90_min, fixed_fee_usd=br.fixed_fee_usd, success_prob=0.999),
    ]


_UNSET = object()


def build_world_graph(costs: "dict[tuple[str, str, str], Price] | None | object" = _UNSET) -> Graph:
    """Build the simulated world. `costs` defaults to the RPW calibration when present;
    pass None for the hand-set placeholder prices in world.py."""
    if costs is _UNSET:
        costs = default_costs()
    g = Graph()

    # Two banks per country; BANK1 is the internationally connected one.
    for c in COUNTRIES.values():
        g.add_node(Node(sender_id(c.code), "sender", c.code, c.currency, f"Sender ({c.name})"))
        g.add_node(Node(receiver_id(c.code), "receiver", c.code, c.currency, f"Receiver ({c.name})"))
        for i in (1, 2):
            g.add_node(Node(_bank_id(c.code, i), "bank", c.code, c.currency, f"{c.code} Bank {i}"))
        inst = _instant_schedule(c)
        # The sender banks at BANK1 (the internationally connected bank), the receiver at
        # BANK2 (a local bank), so wires usually need a domestic last mile, as in real life.
        g.add_edge(Edge(sender_id(c.code), _bank_id(c.code, 1), "debit", "own account", inst, 0, 0, success_prob=1.0))
        g.add_edge(Edge(_bank_id(c.code, 2), receiver_id(c.code), "credit", "own account", inst, 0, 0, success_prob=1.0))
        for a, b in ((1, 2), (2, 1)):
            for e in _domestic_edges(c, _bank_id(c.code, a), _bank_id(c.code, b), f"{c.code} interbank"):
                g.add_edge(e)

    # SWIFT correspondent banking. Hub banks wire directly to anyone (and anyone to a hub).
    # Two non-hub countries need a correspondent in a hub: BANK1:X -> CORR:H -> BANK1:Y,
    # paying the sending-bank fee, an intermediary fee, and an FX spread on each conversion.
    # Wires start within the sender's hours and are credited within the receiver's hours.
    def wire(src: str, dst: str, c: Country, d_ccy: str, fee: float, credit: Country, who: str,
             first_leg: bool = True) -> Edge:
        src_ccy = g.nodes[src].currency
        pct, margin = 0.0, SWIFT.fx_margin
        price = costs.get((c.code, credit.code, "bank")) if (costs and first_leg) else None
        if price is not None:
            # RPW bank quote for the corridor, plus a lifting fee for the correspondent chain
            fee, pct, margin = price.fixed_fee_usd + 10.0, price.pct_fee, price.fx_margin
        return Edge(src, dst, "SWIFT", who, _business_schedule(c, 9, c.swift_cutoff_hour),
                    SWIFT.p50_min, SWIFT.p90_min, fixed_fee_usd=fee, pct_fee=pct,
                    fx_margin=margin if src_ccy != d_ccy else 0.0,
                    success_prob=0.985, max_amount_usd=SWIFT.max_amount_usd,
                    arrival_schedule=_business_schedule(credit, 9, 17))

    for h in COUNTRIES.values():
        if h.hub:
            g.add_node(Node(f"CORR:{h.code}", "bank", h.code, h.currency, f"{h.code} correspondent"))
    for c in COUNTRIES.values():
        for d in COUNTRIES.values():
            if c.code == d.code:
                continue
            if c.hub or d.hub:
                g.add_edge(wire(_bank_id(c.code, 1), _bank_id(d.code, 1), c, d.currency,
                                SWIFT.send_fee_usd, d, f"{c.code} Bank 1"))
            if d.hub and not c.hub:
                g.add_edge(wire(_bank_id(c.code, 1), f"CORR:{d.code}", c, d.currency,
                                SWIFT.send_fee_usd, d, f"{c.code} Bank 1"))
            if c.hub and not d.hub:
                g.add_edge(wire(f"CORR:{c.code}", _bank_id(d.code, 1), c, d.currency,
                                SWIFT.intermediary_fee_usd, d, f"{c.code} correspondent",
                                first_leg=False))

    # Money-transfer operators: pay-in at a local pool, book transfer to a pool in the
    # destination currency (FX at the MTO margin), payout over the local instant rail.
    for m in MTOS:
        for cc in m.countries:
            c = COUNTRIES[cc]
            pool = f"{m.name}:{cc}"
            g.add_node(Node(pool, "mto", cc, c.currency, f"{m.name} {cc} pool"))
            inst = _instant_schedule(c)
            # Pay-in: instant rail or cheap batch (the classic "slow but free bank debit")
            g.add_edge(Edge(_bank_id(cc, 1), pool, f"{c.instant_rail.name} pay-in", m.name, inst,
                            c.instant_rail.p50_min, c.instant_rail.p90_min,
                            fixed_fee_usd=c.instant_rail.fixed_fee_usd, success_prob=0.997,
                            max_amount_usd=m.max_amount_usd, min_kyc_tier=m.min_kyc_tier))
            br = c.batch_rail
            g.add_edge(Edge(_bank_id(cc, 1), pool, f"{br.name} pay-in", m.name,
                            _business_schedule(c, br.open_hour, br.cutoff_hour), br.p50_min, br.p90_min,
                            success_prob=0.999, max_amount_usd=m.max_amount_usd, min_kyc_tier=m.min_kyc_tier))
            # Payout to the receiver's bank
            g.add_edge(Edge(pool, _bank_id(cc, 2), f"{c.instant_rail.name} payout", m.name, inst,
                            c.instant_rail.p50_min, c.instant_rail.p90_min,
                            fixed_fee_usd=c.instant_rail.fixed_fee_usd, success_prob=0.996,
                            max_amount_usd=m.max_amount_usd))
        for a in m.countries:
            for b in m.countries:
                if a == b:
                    continue
                ca = COUNTRIES[a]
                fee, pct, margin = m.fixed_fee_usd, 0.0, m.fx_margin
                price = costs.get((a, b, MTO_SEGMENT[m.name])) if costs else None
                if price is not None:
                    fee, pct, margin = price.fixed_fee_usd, price.pct_fee, price.fx_margin
                g.add_edge(Edge(f"{m.name}:{a}", f"{m.name}:{b}", f"{m.name} book transfer", m.name,
                                _instant_schedule(ca), m.p50_min, m.p90_min,
                                fixed_fee_usd=fee, pct_fee=pct,
                                fx_margin=margin if ca.currency != COUNTRIES[b].currency else 0.0,
                                success_prob=0.99, max_amount_usd=m.max_amount_usd,
                                min_kyc_tier=m.min_kyc_tier))

    # Stablecoin: on-ramp from BANK1 into a global USDC node, off-ramp into BANK2.
    usdc = "USDC"
    g.add_node(Node(usdc, "stablecoin", None, "USDC", "USDC (on-chain)"))
    for c in COUNTRIES.values():
        if not c.stablecoin_ramp:
            continue
        sched = Schedule("US", "UTC", always_open=True)
        g.add_edge(Edge(_bank_id(c.code, 1), usdc, "USDC on-ramp", "ramp", sched,
                        STABLECOIN.p50_min, STABLECOIN.p90_min, pct_fee=STABLECOIN.onramp_fee_pct,
                        fx_margin=STABLECOIN.fx_margin if c.currency != "USD" else 0.0,
                        success_prob=0.985, max_amount_usd=STABLECOIN.max_amount_usd,
                        min_kyc_tier=STABLECOIN.min_kyc_tier))
        g.add_edge(Edge(usdc, _bank_id(c.code, 2), "USDC off-ramp", "ramp", sched,
                        STABLECOIN.p50_min, STABLECOIN.p90_min, pct_fee=STABLECOIN.offramp_fee_pct,
                        fx_margin=STABLECOIN.fx_margin if c.currency != "USD" else 0.0,
                        success_prob=0.98, max_amount_usd=STABLECOIN.max_amount_usd,
                        min_kyc_tier=STABLECOIN.min_kyc_tier))
    return g
