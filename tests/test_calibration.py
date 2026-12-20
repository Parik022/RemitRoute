from remitroute.calibration import MIN_FX_MARGIN, load_costs
from remitroute.graph import build_world_graph
from remitroute.world import COUNTRIES


def test_every_corridor_and_segment_is_priced():
    costs = load_costs()
    for a in COUNTRIES:
        for b in COUNTRIES:
            if a != b:
                for seg in ("bank", "mto_p25", "mto_p50", "mto_p75"):
                    p = costs[(a, b, seg)]
                    assert p.fixed_fee_usd >= 0 and 0 <= p.pct_fee <= 0.05
                    assert MIN_FX_MARGIN <= p.fx_margin <= 0.15


def test_major_corridors_use_corridor_level_evidence():
    costs = load_costs()
    for a, b in [("US", "MX"), ("US", "IN"), ("AE", "IN"), ("GB", "NG"), ("SG", "PH")]:
        assert costs[(a, b, "mto_p50")].level == "corridor"


def test_graph_uses_rpw_prices():
    costs = load_costs()
    g = build_world_graph()
    e = next(e for e in g.out["MTO-Alpha:US"] if e.dst == "MTO-Alpha:MX")
    p = costs[("US", "MX", "mto_p25")]
    assert (e.fixed_fee_usd, e.pct_fee, e.fx_margin) == (p.fixed_fee_usd, p.pct_fee, p.fx_margin)
    placeholder = build_world_graph(costs=None)
    e0 = next(e for e in placeholder.out["MTO-Alpha:US"] if e.dst == "MTO-Alpha:MX")
    assert e0.fixed_fee_usd == 1.5
