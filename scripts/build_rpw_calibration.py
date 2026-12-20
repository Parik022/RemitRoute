"""Build data/rpw/corridor_costs.csv from the World Bank Remittance Prices Worldwide file.

Usage:
    python scripts/build_rpw_calibration.py path/to/rpw_dataset_2011_2025_q3.xlsx

For every ordered pair of the 16 simulated countries and four price segments it writes a
fee model (fixed USD + percentage) and an FX margin:
    bank     median bank quote                      -> first leg of a SWIFT wire
    mto_p25  MTO quote at the 25th cost percentile  -> MTO-Alpha (cheap)
    mto_p50  MTO quote at the median                -> MTO-Beta
    mto_p75  MTO quote at the 75th percentile       -> MTO-Gamma
Each quote gives the fee at USD 200 and USD 500, so fee = fixed + pct * amount is solved
from the two points. Corridors missing from RPW fall back to the sending country's quotes
to all destinations, then to all quotes worldwide; the `level` column says which.
Uses the last four quarters in the file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ISO3 = {"US": "USA", "CA": "CAN", "MX": "MEX", "BR": "BRA", "GB": "GBR", "DE": "DEU", "ES": "ESP",
        "NG": "NGA", "KE": "KEN", "AE": "ARE", "IN": "IND", "PH": "PHL", "SG": "SGP", "JP": "JPN",
        "AU": "AUS", "ZA": "ZAF"}
OUT = Path(__file__).resolve().parents[1] / "data" / "rpw" / "corridor_costs.csv"
SEGMENTS = {"mto_p25": 0.25, "mto_p50": 0.50, "mto_p75": 0.75}


def load(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Dataset (from Q2 2016)", engine="openpyxl")
    periods = sorted(df["period"].dropna().astype(str).unique())[-4:]
    df = df[df["period"].astype(str).isin(periods)].copy()
    num = ["cc1 lcu amount", "cc1 denomination amount", "cc1 lcu fee", "cc1 fx margin",
           "cc1 total cost %", "cc2 lcu amount", "cc2 denomination amount", "cc2 lcu fee"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=num)
    df = df[(df["cc1 lcu amount"] > 0) & (df["cc2 lcu amount"] > 0)]
    fee200 = df["cc1 lcu fee"] * df["cc1 denomination amount"] / df["cc1 lcu amount"]
    fee500 = df["cc2 lcu fee"] * df["cc2 denomination amount"] / df["cc2 lcu amount"]
    pct = ((fee500 - fee200) / (df["cc2 denomination amount"] - df["cc1 denomination amount"])).clip(0, 0.05)
    df["pct_fee"] = pct
    df["fixed_fee_usd"] = (fee200 - pct * df["cc1 denomination amount"]).clip(lower=0)
    df["fx_margin"] = (df["cc1 fx margin"] / 100).clip(0, 0.15)
    df["total_cost_pct_200"] = df["cc1 total cost %"]
    ft = df["firm_type"].astype(str)
    df["kind"] = np.where(ft.str.startswith("Bank"), "bank",
                          np.where(ft.str.contains("Money Transfer Operator"), "mto", "other"))
    df["transparent"] = df["transparent"].astype(str).str.lower().eq("yes")
    df.attrs["periods"] = periods
    return df


def segment_row(q: pd.DataFrame, seg: str) -> dict | None:
    if seg == "bank":
        b = q[q.kind == "bank"]
        if len(b) < 3:
            return None
        t = b[b.transparent]
        margin = t.fx_margin.median() if len(t) >= 3 else b.fx_margin.median()
        return dict(fixed_fee_usd=b.fixed_fee_usd.median(), pct_fee=b.pct_fee.median(),
                    fx_margin=margin, total_cost_pct_200=b.total_cost_pct_200.median(), n_quotes=len(b))
    m = q[(q.kind == "mto") & q.transparent].sort_values("total_cost_pct_200")
    if len(m) < 3:
        return None
    pick = m.iloc[int(round(SEGMENTS[seg] * (len(m) - 1)))]
    return dict(fixed_fee_usd=pick.fixed_fee_usd, pct_fee=pick.pct_fee, fx_margin=pick.fx_margin,
                total_cost_pct_200=pick.total_cost_pct_200, n_quotes=len(m))


def build(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, a3 in ISO3.items():
        for b, b3 in ISO3.items():
            if a == b:
                continue
            for seg in ["bank", *SEGMENTS]:
                for level, q in (("corridor", df[(df.source_code == a3) & (df.destination_code == b3)]),
                                 ("source", df[df.source_code == a3]),
                                 ("global", df)):
                    r = segment_row(q, seg)
                    if r is not None:
                        rows.append(dict(source=a, destination=b, segment=seg, level=level, **r))
                        break
    out = pd.DataFrame(rows)
    for c in ("fixed_fee_usd", "pct_fee", "fx_margin", "total_cost_pct_200"):
        out[c] = out[c].astype(float).round(5)
    return out


def main() -> None:
    df = load(sys.argv[1])
    out = build(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"periods {df.attrs['periods']}, {len(df):,} quotes -> {len(out)} rows in {OUT}")
    print(out.groupby(["segment", "level"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
