"""Static description of the simulated world: countries, currencies, rails and providers.

Everything here is *configuration*, not behaviour. Numbers are first-pass values taken
from public sources (rail operating hours, typical fee bands); the plan is to calibrate
fees and FX margins per corridor against the World Bank Remittance Prices Worldwide
(RPW) dataset and to replace the FX snapshot with ECB reference-rate history.
Hop-level delays and failures are simulated and documented as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# USD value of one unit of each currency. Placeholder snapshot; to be replaced by a
# dated ECB reference-rate series (see docs/design.md, "Data plan").
USD_PER_UNIT: dict[str, float] = {
    "USD": 1.0,
    "CAD": 0.72,
    "MXN": 0.055,
    "BRL": 0.18,
    "GBP": 1.33,
    "EUR": 1.16,
    "NGN": 0.00068,
    "KES": 0.0077,
    "AED": 0.2723,
    "INR": 0.0112,
    "PHP": 0.017,
    "SGD": 0.77,
    "JPY": 0.0064,
    "AUD": 0.66,
    "ZAR": 0.058,
    "USDC": 1.0,  # stablecoin, treated as a currency of its own
}


@dataclass(frozen=True)
class Rail:
    """A domestic payment rail."""

    name: str
    instant: bool  # True: 24x7 real-time; False: business-day batch with a cut-off
    fixed_fee_usd: float
    p50_min: float
    p90_min: float
    open_hour: int = 0  # local time, only used when instant is False
    cutoff_hour: int = 24


@dataclass(frozen=True)
class Country:
    code: str  # ISO 3166-1 alpha-2, also used for the holiday calendar
    name: str
    currency: str
    tz: str
    instant_rail: Rail
    batch_rail: Rail
    swift_cutoff_hour: int = 17  # local cut-off for outbound wires
    hub: bool = False  # acts as a correspondent-banking hub
    stablecoin_ramp: bool = False
    weekend: tuple[int, ...] = (5, 6)  # Python weekday numbers (Mon=0)
    # Hard compliance cap on a single outbound transfer, in USD. None = no cap
    # modelled. India's Liberalised Remittance Scheme caps residents at USD 250k
    # per financial year; we apply it per transfer as a first approximation.
    outbound_cap_usd: float | None = None
    lat: float = 0.0
    lon: float = 0.0


def _instant(name: str, fee: float = 0.05, p50: float = 0.5, p90: float = 2.0) -> Rail:
    return Rail(name, True, fee, p50, p90)


def _batch(name: str, open_h: int = 9, cutoff_h: int = 16, p50: float = 180, p90: float = 480) -> Rail:
    return Rail(name, False, 0.0, p50, p90, open_h, cutoff_h)


COUNTRIES: dict[str, Country] = {c.code: c for c in [
    Country("US", "United States", "USD", "America/New_York",
            _instant("FedNow", 0.045), _batch("ACH", 8, 16, 240, 1440),
            hub=True, stablecoin_ramp=True, lat=38.9, lon=-77.0),
    Country("CA", "Canada", "CAD", "America/Toronto",
            _instant("Interac e-Transfer", 1.0, 1, 30), _batch("EFT", 8, 17, 600, 1440),
            lat=45.4, lon=-75.7),
    Country("MX", "Mexico", "MXN", "America/Mexico_City",
            _instant("SPEI", 0.3), _batch("SPEI batch", 8, 17, 30, 120),
            stablecoin_ramp=True, lat=19.4, lon=-99.1),
    Country("BR", "Brazil", "BRL", "America/Sao_Paulo",
            _instant("Pix", 0.0), _batch("TED", 6, 17, 30, 120),
            stablecoin_ramp=True, lat=-15.8, lon=-47.9),
    Country("GB", "United Kingdom", "GBP", "Europe/London",
            _instant("Faster Payments", 0.1), _batch("Bacs", 9, 17, 2880, 4320),
            hub=True, stablecoin_ramp=True, lat=51.5, lon=-0.1),
    Country("DE", "Germany", "EUR", "Europe/Berlin",
            _instant("SEPA Instant", 0.2, 0.2, 1), _batch("SEPA Credit Transfer", 8, 16, 600, 1440),
            hub=True, stablecoin_ramp=True, lat=52.5, lon=13.4),
    Country("ES", "Spain", "EUR", "Europe/Madrid",
            _instant("SEPA Instant", 0.2, 0.2, 1), _batch("SEPA Credit Transfer", 8, 16, 600, 1440),
            lat=40.4, lon=-3.7),
    Country("NG", "Nigeria", "NGN", "Africa/Lagos",
            _instant("NIP", 0.05, 1, 15), _batch("NEFT (NG)", 9, 15, 600, 1440),
            stablecoin_ramp=True, outbound_cap_usd=10_000, lat=9.1, lon=7.4),
    Country("KE", "Kenya", "KES", "Africa/Nairobi",
            _instant("PesaLink", 0.2, 1, 10), _batch("EFT (KE)", 9, 15, 1440, 2880),
            stablecoin_ramp=True, lat=-1.3, lon=36.8),
    Country("AE", "United Arab Emirates", "AED", "Asia/Dubai",
            _instant("Aani", 0.1), _batch("UAEFTS", 8, 15, 120, 480),
            hub=True, stablecoin_ramp=True, lat=25.2, lon=55.3),
    Country("IN", "India", "INR", "Asia/Kolkata",
            _instant("UPI", 0.0, 0.2, 1), _batch("NEFT", 0, 24, 30, 60),
            outbound_cap_usd=250_000, lat=28.6, lon=77.2),
    Country("PH", "Philippines", "PHP", "Asia/Manila",
            _instant("InstaPay", 0.3, 1, 5), _batch("PESONet", 9, 15, 300, 1440),
            stablecoin_ramp=True, lat=14.6, lon=121.0),
    Country("SG", "Singapore", "SGD", "Asia/Singapore",
            _instant("FAST", 0.0, 0.2, 1), _batch("GIRO", 9, 16, 1440, 2880),
            hub=True, stablecoin_ramp=True, lat=1.35, lon=103.8),
    Country("JP", "Japan", "JPY", "Asia/Tokyo",
            _instant("Zengin (24x7)", 0.9, 1, 10), _batch("Zengin core hours", 8, 15, 60, 240),
            hub=True, stablecoin_ramp=True, lat=35.7, lon=139.7),
    Country("AU", "Australia", "AUD", "Australia/Sydney",
            _instant("NPP / Osko", 0.1), _batch("BECS", 9, 16, 1440, 2880),
            lat=-35.3, lon=149.1),
    Country("ZA", "South Africa", "ZAR", "Africa/Johannesburg",
            _instant("PayShap", 0.4, 1, 5), _batch("EFT (ZA)", 8, 15, 1440, 2880),
            lat=-25.7, lon=28.2),
]}


@dataclass(frozen=True)
class MTOProfile:
    """A generic money-transfer operator (fictional; no real brand)."""

    name: str
    countries: tuple[str, ...]
    fixed_fee_usd: float
    fx_margin: float  # fraction lost on conversion vs mid-market
    p50_min: float
    p90_min: float
    max_amount_usd: float
    min_kyc_tier: int = 1


_ALL = tuple(COUNTRIES)

MTOS: list[MTOProfile] = [
    # Low cost, broad coverage, moderate speed (prefunded pools in each currency)
    MTOProfile("MTO-Alpha", _ALL, 1.5, 0.0045, 30, 240, 50_000),
    # Fast but pricier, strong in Asia and the Gulf
    MTOProfile("MTO-Beta", ("US", "GB", "DE", "AE", "IN", "PH", "SG", "JP", "AU", "CA"),
               3.99, 0.012, 2, 15, 10_000),
    # Mobile-money focus: Africa, LatAm, South and Southeast Asia
    MTOProfile("MTO-Gamma", ("US", "GB", "DE", "ES", "AE", "NG", "KE", "ZA", "MX", "BR", "PH", "IN"),
               2.99, 0.018, 5, 60, 3_000),
]


@dataclass(frozen=True)
class SwiftProfile:
    send_fee_usd: float = 30.0  # sending-bank wire fee
    intermediary_fee_usd: float = 15.0  # deducted by each correspondent hop
    fx_margin: float = 0.025  # bank retail FX spread
    p50_min: float = 90
    p90_min: float = 1440
    max_amount_usd: float = 1_000_000


SWIFT = SwiftProfile()


@dataclass(frozen=True)
class StablecoinProfile:
    onramp_fee_pct: float = 0.008
    offramp_fee_pct: float = 0.01
    fx_margin: float = 0.006  # spread on the fiat leg
    p50_min: float = 10
    p90_min: float = 45
    max_amount_usd: float = 10_000
    min_kyc_tier: int = 2


STABLECOIN = StablecoinProfile()


@dataclass
class Compliance:
    """Hard constraints applied before the search. Edges that break them are removed."""

    kyc_tier: int = 1  # 1 = basic, 2 = full KYC
    blocked_corridors: set[tuple[str, str]] = field(default_factory=set)  # (from, to) country pairs
    blocked_edge_kinds: set[str] = field(default_factory=set)
