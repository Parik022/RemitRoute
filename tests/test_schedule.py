from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from remitroute.schedule import Schedule

NY = ZoneInfo("America/New_York")
ACH = Schedule("US", "America/New_York", always_open=False, open_hour=8, cutoff_hour=16)


def utc(y, m, d, h, mi=0, tz=NY):
    return datetime(y, m, d, h, mi, tzinfo=tz).astimezone(timezone.utc)


def test_always_open_is_identity():
    t = utc(2026, 12, 25, 3)
    assert Schedule("US", "America/New_York").next_start(t) == t


def test_within_window_starts_now():
    t = utc(2026, 12, 21, 10)  # Monday
    assert ACH.next_start(t) == t


def test_before_open_waits_for_open():
    assert ACH.next_start(utc(2026, 12, 21, 6)) == utc(2026, 12, 21, 8)


def test_after_cutoff_rolls_to_next_business_day():
    assert ACH.next_start(utc(2026, 12, 21, 16, 30)) == utc(2026, 12, 22, 8)


def test_christmas_and_weekend_are_skipped():
    # Thu 24 Dec after cut-off -> Fri 25 holiday -> weekend -> Mon 28 Dec
    assert ACH.next_start(utc(2026, 12, 24, 17)) == utc(2026, 12, 28, 8)


def test_gulf_weekend_is_saturday_sunday():
    ae = Schedule("AE", "Asia/Dubai", always_open=False, open_hour=8, cutoff_hour=15, weekend=(5, 6))
    fri = utc(2027, 1, 8, 10, tz=ZoneInfo("Asia/Dubai"))
    assert ae.next_start(fri) == fri


def test_fifo_monotone():
    t = utc(2026, 12, 18, 0)
    prev = ACH.next_start(t)
    for _ in range(24 * 14):
        t += timedelta(minutes=37)
        cur = ACH.next_start(t)
        assert cur >= prev and cur >= t
        prev = cur
