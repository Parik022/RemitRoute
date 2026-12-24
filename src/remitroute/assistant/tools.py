"""The two things the LLM may do: ask the router for a quote, and look inside one route.

There is deliberately no tool that sends money. All arithmetic (time zones, deadlines,
currency conversion, differences between routes) happens here, and results are written the
way a person would read them, so the model only has to copy.

Two choices keep the model from guessing a country. The country fields are not limited to the
supported codes in the schema, because a model that may only answer with a supported country turns
Paris into Germany; an unsupported code comes back as an error instead. And each country must come
with the user's own words for it, which are looked up in what the user wrote.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..world import COUNTRIES

CODES = sorted(COUNTRIES)
CURRENCIES = sorted({c.currency for c in COUNTRIES.values()})
MAX_DEADLINE_HOURS = 24 * 60
# words that do not name a place: "send 300 pounds" is no evidence that the sender is in the UK
_NOT_A_PLACE = {c.lower() for c in CURRENCIES} | set(
    "dollar dollars buck bucks pound pounds quid sterling euro euros yen rupee rupees peso pesos real reais dirham "
    "dirhams shilling shillings naira rand k thousand hundred lakh lakhs crore crores million grand "
    "a an and at bank for from here home in it me money my of our pay please send sending someone the there to transfer "
    "want with".split())


class ToolError(ValueError):
    """Sent back to the model so that it can correct the call or ask the user."""


class QuoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    origin: str
    origin_words: str
    destination: str
    destination_words: str
    amount: float = Field(gt=0, allow_inf_nan=False)
    currency: str
    deadline_hours: float | None = Field(None, gt=0, le=MAX_DEADLINE_HOURS)
    arrive_by: datetime | None = None
    arrive_by_zone: Literal["sender", "receiver"] = "receiver"
    depart_at: datetime | None = None
    fully_verified: bool = False

    @field_validator("arrive_by", "depart_at", mode="before")
    @classmethod
    def local_time(cls, v):
        if v is None:
            return None
        try:
            t = datetime.fromisoformat(v)
        except (TypeError, ValueError):
            raise ValueError("write it like 2026-03-05T18:00") from None
        if t.tzinfo or "T" not in v:  # an offset would be the model doing time-zone sums; no time would mean midnight
            raise ValueError("write a local date and time with no offset, like 2026-03-05T18:00")
        return t


class RouteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: int = Field(ge=1)


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


TOOLS = [
    _fn("quote_routes",
        "Ask the RemitRoute engine for every worthwhile route for one transfer. It returns the routes and says "
        "which one it recommends. Call it as soon as the sender country, receiver country, amount and currency "
        "are known, and again whenever any of them or the deadline changes.",
        dict(origin=dict(type="string", description="ISO 2-letter code of the country the money is sent from, even "
                                                   "if it is not a supported one"),
             origin_words=dict(type="string", description="the user's exact words that say where the money is sent "
                                                          "from, copied from their message. If there are none, do not "
                                                          "call this tool: ask"),
             destination=dict(type="string", description="ISO 2-letter code of the country the money is received in, "
                                                        "even if it is not a supported one"),
             destination_words=dict(type="string", description="the user's exact words that say where it is received"),
             amount=dict(type="number", description="amount as the user said it; do not convert it"),
             currency=dict(type="string", enum=CURRENCIES, description="currency of that amount"),
             deadline_hours=dict(type="number", description="only for a relative deadline such as 'within 6 hours'"),
             arrive_by=dict(type="string", description="only for a calendar deadline: local date and time with no "
                                                       "offset, e.g. 2026-03-05T18:00"),
             arrive_by_zone=dict(type="string", enum=["sender", "receiver"],
                                 description="whose local time arrive_by is in; receiver unless the user says otherwise"),
             depart_at=dict(type="string", description="sender's local date and time, only if the user is not "
                                                       "sending now"),
             fully_verified=dict(type="boolean", description="true only if the user says their identity check "
                                                             "(full KYC) is complete")),
        ["origin", "origin_words", "destination", "destination_words", "amount", "currency"]),
    _fn("route_details",
        "Look inside one route from the latest quote: each hop with its fee, times and exchange rate, and what "
        "pushed the engine's delay and failure forecasts up or down. Use it for questions about steps, fees or why.",
        dict(route=dict(type="integer", description="route number from the latest quote")), ["route"]),
]


def _money(x: float, ccy: str) -> str:
    return f"{x:,.2f} {ccy}"


def _pct(p: float) -> str:
    return f"{p * 100:.1f}".rstrip("0").rstrip(".") + "%"


def _plain(s: str) -> str:
    """Lower case words only, so that punctuation and spacing do not matter."""
    return " ".join(re.findall(r"\w+", s.casefold()))


def _span(td: timedelta) -> str:
    m = round(td.total_seconds() / 60)
    d, h, m = m // 1440, m % 1440 // 60, m % 60
    return " ".join(f"{v} {u}{'' if v == 1 else 's'}" for v, u in ((d, "day"), (h, "hour"), (m, "minute")) if v) \
        or "under a minute"


def _local(t: datetime, cc: str) -> str:
    t = t.astimezone(ZoneInfo(COUNTRIES[cc].tz))
    return f"{t:%a} {t.day} {t:%b %Y}, {t.hour % 12 or 12}:{t:%M %p}"


class ToolBox:
    """Runs tool calls for one reply and remembers the latest quote."""

    def __init__(self, engine, now: datetime, user_text: str):
        self.engine, self.now = engine, now
        self.user_words = set(_plain(user_text).split())
        self.quote: dict | None = None  # the engine's full answer, for the API caller
        self.args: dict | None = None  # what the engine was actually asked
        self.summary: dict | None = None  # what the model saw

    def run(self, name: str, arguments: str) -> tuple[dict, bool]:
        """(result, ok). A bad call is an answer for the model, never an exception."""
        try:
            raw = json.loads(arguments or "{}")
            if name == "quote_routes":
                return self._quote(QuoteArgs.model_validate(raw)), True
            if name == "route_details":
                return self._details(RouteArgs.model_validate(raw).route), True
            raise ToolError(f"there is no tool called {name!r}")
        except json.JSONDecodeError:
            return dict(error="the arguments were not valid JSON"), False
        except ValidationError as e:
            return dict(error="; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())), False
        except ToolError as e:
            return dict(error=str(e)), False

    def _quote(self, a: QuoteArgs) -> dict:
        from ..service import QuoteRequest

        for side, cc, words in (("sending", a.origin, a.origin_words), ("receiving", a.destination, a.destination_words)):
            place = [w for w in _plain(words).split() if w not in _NOT_A_PLACE and not w[0].isdigit()]
            if not place or not self.user_words.issuperset(place):
                raise ToolError(f"the user has not said which country is the {side} one; ask them")
            if cc not in COUNTRIES:
                raise ToolError(f"{cc} is not supported; tell the user. Supported: {', '.join(CODES)}")
        if a.currency not in CURRENCIES:
            raise ToolError(f"{a.currency} is not supported; supported: {', '.join(CURRENCIES)}")
        if a.deadline_hours and a.arrive_by:
            raise ToolError("give deadline_hours or arrive_by, not both")
        tz = {"sender": ZoneInfo(COUNTRIES[a.origin].tz), "receiver": ZoneInfo(COUNTRIES[a.destination].tz)}
        depart = self.now
        if a.depart_at:
            depart = a.depart_at.replace(tzinfo=tz["sender"])
            if depart < self.now - timedelta(minutes=5):
                raise ToolError("depart_at is in the past")
        depart = depart.astimezone(timezone.utc)
        hours = a.deadline_hours
        if a.arrive_by:
            by = a.arrive_by.replace(tzinfo=tz[a.arrive_by_zone])
            hours = (by - depart).total_seconds() / 3600
            if hours <= 0:
                raise ToolError("arrive_by is not after the sending time")
            if hours > MAX_DEADLINE_HOURS:
                raise ToolError("arrive_by is too far in the future")

        home = COUNTRIES[a.origin].currency
        amount = a.amount
        if a.currency != home:
            g = self.engine.graph_on(depart.date())
            amount = round(g.to_usd(a.amount, a.currency) / g.to_usd(1, home), 2)
            if amount <= 0:
                raise ToolError("the amount is too small")
        self.args = dict(origin=a.origin, destination=a.destination, amount=amount, depart=depart.isoformat(),
                         deadline_hours=hours, kyc=2 if a.fully_verified else 1)
        q = self.engine.quote(QuoteRequest(**self.args))[0]
        self.quote = q

        out: dict[str, Any] = dict(
            sending=_money(amount, home), from_country=COUNTRIES[a.origin].name,
            to_country=COUNTRIES[a.destination].name, sent_at=f"{_local(depart, a.origin)} sender time")
        if a.currency != home:
            out["converted_from"] = f"{_money(a.amount, a.currency)} at that day's mid-market rate"
        if hours:
            by = depart + timedelta(hours=hours)
            in_hours = f" ({hours:g} hours)" if hours >= 24 and hours == int(hours) else ""
            out["deadline"] = (f"{_span(timedelta(hours=hours))}{in_hours} after sending: {_local(by, a.destination)} receiver "
                               f"time, {_local(by, a.origin)} sender time")
        if not q["routes"]:
            self.summary = out | dict(recommended_route=None, routes=[], note=(
                "No feasible route: the amount is outside every provider's limits, the fees would use it up, or a "
                "higher identity check is needed."))
            return self.summary
        rec = q["recommended"]
        cheapest = min(r["cost_usd"] for r in q["routes"])
        out["recommended_route"] = rec + 1
        out["routes"] = [self._row(i, r, cheapest, depart, a.destination, bool(hours))
                         for i, r in enumerate(q["routes"])]
        risk = q["routes"][rec].get("risk")
        if hours and risk:
            meets = risk["p_on_time"] >= q["confidence"]
            out["meets_reliability_target"] = meets
            out["how_it_was_chosen"] = (
                f"cheapest route with at least a {_pct(q['confidence'])} chance of arriving on time" if meets else
                f"NO route reaches the {_pct(q['confidence'])} on-time target; this is the one most likely to make it")
        elif risk:
            out["how_it_was_chosen"] = "no deadline given, so the cheapest route that is dependable"
        self.summary = out
        return out

    @staticmethod
    def _row(i: int, r: dict, cheapest: float, depart: datetime, dest: str, deadline: bool) -> dict:
        row = dict(route=i + 1, path=" > ".join(r["rails"]), they_receive=_money(r["received"], r["currency"]),
                   total_cost=f"{r['cost_usd']:,.2f} USD ({r['cost_pct']:.2f}%)")
        if r["cost_usd"] > cheapest:
            row["more_expensive_than_cheapest_by"] = f"{r['cost_usd'] - cheapest:,.2f} USD"
        risk = r.get("risk")
        if risk:
            row["chance_delivered"] = _pct(risk["p_success"])
            if deadline:
                row["chance_on_time"] = _pct(risk["p_on_time"])
            for key, name in (("arrival_p50", "typical_arrival"), ("arrival_p90", "arrival_9_times_in_10_by")):
                if risk[key]:
                    t = datetime.fromisoformat(risk[key])
                    row[name] = f"{_local(t, dest)} receiver time ({_span(t - depart)} after sending)"
        return row

    def _details(self, n: int) -> dict:
        if not self.quote or not self.quote["routes"]:
            raise ToolError("there is no quote yet in this reply; call quote_routes first")
        q = self.quote
        if n > len(q["routes"]):
            raise ToolError(f"route must be between 1 and {len(q['routes'])}")
        r = q["routes"][n - 1]
        hops = []
        for k, h in enumerate(r["hops"], 1):
            hop = dict(step=k, rail=h["rail"], provider=h["provider"], sent_from=h["src_label"], to=h["dst_label"],
                       starts=f"{_local(datetime.fromisoformat(h['start']), q['origin'])} sender time",
                       arrives=f"{_local(datetime.fromisoformat(h['arrive']), q['destination'])} receiver time",
                       fee=_money(h["fee"], h["ccy_in"]), amount_after=_money(h["amount_out"], h["ccy_out"]))
            if h["fx_rate"]:
                hop["exchange_rate"] = f"1 {h['ccy_in']} = {h['fx_rate']:.4f} {h['ccy_out']}"
            hops.append(hop)
        out = dict(route=n, planned_steps=hops, note="planned times are the advertised ones; forecasts are in the quote")
        if n - 1 == q["recommended"] and q.get("explanation"):
            out["forecast_reasons"] = [dict(rail=e["rail"], pushes=[
                f"{x['label']} {'raises' if x['effect'] > 1 else 'lowers'} the expected "
                f"{'delay' if x['target'] == 'delay' else 'failure risk'}" for x in e["reasons"]])
                for e in q["explanation"]]
        return out
