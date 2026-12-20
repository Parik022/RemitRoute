"""Daily FX rates: real where public data exists, simulated (and labelled) where not.

Real: US Federal Reserve H.10 noon buying rates (via the datasets/exchange-rates mirror on
GitHub), vendored in data/fx/fed_h10_usd_per_unit.csv for AUD BRL CAD EUR GBP INR JPY MXN
SGD ZAR. AED is pegged at 3.6725 per USD (real). NGN, KES and PHP are not in H.10, so they
follow a seeded random walk anchored on the static snapshot (simulated; documented).
"""
from __future__ import annotations

import csv
import math
import random
from bisect import bisect_right
from datetime import date, timedelta
from pathlib import Path

from .world import USD_PER_UNIT

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "fx" / "fed_h10_usd_per_unit.csv"
AED_PEG = 1 / 3.6725
SIMULATED = {"NGN": 0.0009, "KES": 0.0003, "PHP": 0.0003}  # daily log-vol (drift-free)


class FxHistory:
    def __init__(self, path: Path | str = DEFAULT_PATH, seed: int = 7):
        self._dates: dict[str, list[date]] = {}
        self._vals: dict[str, list[float]] = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                c = row["currency"]
                self._dates.setdefault(c, []).append(date.fromisoformat(row["date"]))
                self._vals.setdefault(c, []).append(float(row["usd_per_unit"]))
        self.real_currencies = sorted(self._dates) + ["AED"]
        self.start = min(d[0] for d in self._dates.values())
        self.end = max(d[-1] for d in self._dates.values())
        self._sim: dict[str, dict[date, float]] = {}
        rng = random.Random(seed)
        for c, vol in SIMULATED.items():
            series, level, d = {}, math.log(USD_PER_UNIT[c]), self.end
            # walk backwards from the snapshot so the latest value equals the snapshot
            while d >= self.start:
                series[d] = math.exp(level)
                level += rng.gauss(0, vol)
                d -= timedelta(days=1)
            self._sim[c] = series

    def rate(self, currency: str, day: date) -> float:
        """USD value of one unit of `currency` on `day` (last available fixing)."""
        if currency in ("USD", "USDC"):
            return 1.0
        if currency == "AED":
            return AED_PEG
        if currency in self._sim:
            d = min(max(day, self.start), self.end)
            return self._sim[currency][d]
        ds = self._dates[currency]
        i = bisect_right(ds, day) - 1
        return self._vals[currency][max(i, 0)]

    def rates_on(self, day: date) -> dict[str, float]:
        return {c: self.rate(c, day) for c in USD_PER_UNIT}
