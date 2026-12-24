"""Request limits for the public assistant, so that one visitor cannot use up the model's quota.

Counts live in memory, per server process. On a host that runs several copies each has its own
counts, so treat these as a brake on abuse, not a billing guarantee; the provider's own quota is
the hard stop.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque

MAX_VISITORS = 10_000  # forget the least recently seen beyond this, so memory stays bounded


class Limits:
    def __init__(self, per_visitor: int = 6, visitor_window: float = 60, per_day: int = 200):
        self.per_visitor, self.visitor_window, self.per_day = per_visitor, visitor_window, per_day
        self._visitors: OrderedDict[str, deque[float]] = OrderedDict()
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self, visitor: str, now: float | None = None) -> float:
        """0 if this request may go ahead (and count it), otherwise the seconds until it may."""
        now = time.monotonic() if now is None else now
        with self._lock:
            mine = self._visitors.setdefault(visitor, deque())
            self._visitors.move_to_end(visitor)
            while len(self._visitors) > MAX_VISITORS:
                self._visitors.popitem(last=False)
            for hits, limit, window in ((mine, self.per_visitor, self.visitor_window), (self._all, self.per_day, 86_400)):
                while hits and hits[0] <= now - window:
                    hits.popleft()
                if len(hits) >= limit:
                    return hits[0] + window - now if hits else window
            mine.append(now)
            self._all.append(now)
            return 0
