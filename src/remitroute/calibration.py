"""Corridor price calibration from the World Bank Remittance Prices Worldwide data.

data/rpw/corridor_costs.csv is built by scripts/build_rpw_calibration.py from the RPW
workbook (last four quarters). Each row is a fee model for one corridor and segment:
fee = fixed_fee_usd + pct_fee * amount, plus an FX margin on conversion.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "rpw" / "corridor_costs.csv"
MTO_SEGMENT = {"MTO-Alpha": "mto_p25", "MTO-Beta": "mto_p50", "MTO-Gamma": "mto_p75"}
# A transparent quote with a 0% margin usually means the provider pays out in the sender's
# currency; any real conversion costs something, so cross-currency hops get at least this.
MIN_FX_MARGIN = 0.003


@dataclass(frozen=True)
class Price:
    fixed_fee_usd: float
    pct_fee: float
    fx_margin: float
    level: str  # corridor | source | global: how specific the RPW evidence is
    n_quotes: int


def load_costs(path: Path | str = DEFAULT_PATH) -> dict[tuple[str, str, str], Price]:
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[(r["source"], r["destination"], r["segment"])] = Price(
                float(r["fixed_fee_usd"]), float(r["pct_fee"]),
                max(float(r["fx_margin"]), MIN_FX_MARGIN), r["level"], int(r["n_quotes"]))
    return out


def default_costs() -> dict[tuple[str, str, str], Price] | None:
    return load_costs() if DEFAULT_PATH.exists() else None
