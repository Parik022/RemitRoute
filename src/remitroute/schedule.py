"""Business-day calendars: when does a rail accept a payment?

Uses real public holidays (the `holidays` package) and each country's weekend, in
local time. All times passed in and out are timezone-aware UTC datetimes.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import holidays as _holidays


@lru_cache(maxsize=None)
def _holiday_calendar(country: str):
    return _holidays.country_holidays(country)


@dataclass(frozen=True)
class Schedule:
    """When an edge accepts work.

    always_open: 24x7 rails (instant payments, stablecoins, MTO internal books).
    Otherwise payments are accepted on business days between open_hour and
    cutoff_hour local time; anything later waits for the next business day.
    """

    country: str
    tz: str
    always_open: bool = True
    open_hour: int = 0
    cutoff_hour: int = 24
    weekend: tuple[int, ...] = (5, 6)

    def is_business_day(self, local_date) -> bool:
        return local_date.weekday() not in self.weekend and local_date not in _holiday_calendar(self.country)

    def next_start(self, t: datetime) -> datetime:
        """Earliest time >= t at which this edge will start processing. Monotone in t (FIFO)."""
        if self.always_open:
            return t
        zone = ZoneInfo(self.tz)
        local = t.astimezone(zone)
        for _ in range(30):  # longest holiday runs are well under 30 days
            day = local.date()
            if self.is_business_day(day):
                open_at = datetime(day.year, day.month, day.day, self.open_hour, tzinfo=zone)
                if self.cutoff_hour >= 24:
                    cutoff = datetime(day.year, day.month, day.day, tzinfo=zone) + timedelta(days=1)
                else:
                    cutoff = datetime(day.year, day.month, day.day, self.cutoff_hour, tzinfo=zone)
                if local < open_at:
                    return open_at.astimezone(timezone.utc)
                if local < cutoff:
                    return local.astimezone(timezone.utc)
            nxt = day + timedelta(days=1)
            local = datetime(nxt.year, nxt.month, nxt.day, tzinfo=zone)
        raise RuntimeError(f"no business day within 30 days for {self.country}")
