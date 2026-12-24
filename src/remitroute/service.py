"""HTTP API: quotes with risk profiles, simulated transfers, and live hop tracking.

    uvicorn remitroute.service:app --port 8000        (or: remitroute-api)

    POST /v1/quotes                 Pareto routes + on-time probability + the pick + reasons
    POST /v1/assistant              the same quote from a plain-language request (needs LLM_API_KEY)
    POST /v1/transfers              send money on a quoted route (runs in the simulated world)
    GET  /v1/transfers/{id}         where the money is now, hop by hop
    GET  /v1/transfers/{id}/events  the same as a Server-Sent Events stream
    GET  /v1/transfers/{id}/ledger  its double-entry postings
    GET  /v1/ledger/check           reconcile every transfer
    GET  /v1/operators              live health posterior per operator (the bandit's view)
    GET  /healthz, /metrics

Transfers run in the simulated world (hidden outages, delays, failures) and are replayed
on an accelerated clock: REMITROUTE_SPEED simulated seconds per real second (default
3600, so a one-hour hop shows up after one second). Every finished hop feeds the
operator-health posterior that the next quote uses, so a provider that starts failing
gets routed around within minutes of simulated time.

Transfers, hop events and ledger postings live in SQLite (REMITROUTE_DB), see payments.py:
a restarted server picks up every transfer where it was, several workers can share the
file, and POST /v1/transfers with an Idempotency-Key header is safe to retry.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .bandit import OperatorHealth
from .failover import REFUND, REFUND_MINUTES, HopEvent, execute
from .fx import FxHistory
from .graph import Graph, build_world_graph
from .limits import Limits
from .payments import IdempotencyConflict, Store
from .risk import RiskProfile, candidate_routes, pick_chance_constrained, profile_routes
from .router import Route, find_routes, pick
from .simulator import HiddenWorld
from .world import COUNTRIES, Compliance

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
SPEED = float(os.environ.get("REMITROUTE_SPEED", "3600"))
MC_SAMPLES = int(os.environ.get("REMITROUTE_MC", "400"))
DB_PATH = Path(os.environ.get("REMITROUTE_DB", ROOT / "var" / "remitroute.db"))
ASK_LIMITS = Limits(per_visitor=int(os.environ.get("REMITROUTE_ASK_PER_MINUTE", "6")),
                    per_day=int(os.environ.get("REMITROUTE_ASK_PER_DAY", "200")))
# tried when the first model is overloaded or out of its daily quota (Gemini counts each model separately)
FALLBACK_MODEL = os.environ.get("LLM_FALLBACK_MODEL", "" if os.environ.get("LLM_BASE_URL") else "gemini-3.5-flash-lite")
FX_LAST = date(2026, 12, 11)  # last day of the vendored FX history


class QuoteRequest(BaseModel):
    origin: str = Field("US", description="ISO country code of the sender")
    destination: str = Field("JP", description="ISO country code of the receiver")
    amount: float = Field(2000, gt=0, description="amount in the sender's currency")
    depart: datetime | None = Field(None, description="ISO 8601 time, default now")
    kyc: int = Field(1, ge=1, le=2)
    deadline_hours: float | None = Field(None, gt=0, description="must arrive within this many hours")
    confidence: float = Field(0.9, gt=0, lt=1)
    explain: bool = True

    @field_validator("origin", "destination")
    @classmethod
    def known_country(cls, v: str) -> str:
        v = v.upper()
        if v not in COUNTRIES:
            raise ValueError(f"unknown country {v!r}; known: {', '.join(sorted(COUNTRIES))}")
        return v


class TransferRequest(QuoteRequest):
    route: int | None = Field(None, description="index into the quote's routes; default the recommended one")
    failover: bool = True


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class AssistantRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=20, description="the conversation so far, oldest first")

    @field_validator("messages")
    @classmethod
    def ends_with_user(cls, v: list[ChatMessage]) -> list[ChatMessage]:
        if v[-1].role != "user":
            raise ValueError("the last message must be from the user")
        return v


@dataclass
class Transfer:
    id: str
    request: dict
    route: dict
    depart: datetime
    created_wall: float
    delivered: bool
    end: datetime
    received: float
    recv_ccy: str
    failovers: int
    events: list[HopEvent] = field(default_factory=list)

    @property
    def reroutes(self) -> set[int]:
        """Indexes of the first hop of each re-route."""
        return {b.hop for a, b in zip(self.events, self.events[1:]) if b.attempt > a.attempt}

    def record(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "events"}
        return d | dict(depart=self.depart.isoformat(), end=self.end.isoformat())

    @classmethod
    def from_record(cls, d: dict, events: list[dict]) -> "Transfer":
        evs = [HopEvent(**(e | {k: datetime.fromisoformat(e[k]) for k in ("ready", "start", "end")})) for e in events]
        return cls(**(d | dict(depart=datetime.fromisoformat(d["depart"]), end=datetime.fromisoformat(d["end"]))),
                   events=evs)

    def visible_at(self, ev_time: datetime) -> float:
        return self.created_wall + (ev_time - self.depart).total_seconds() / SPEED

    def view(self, now_wall: float | None = None) -> dict:
        now_wall = time.time() if now_wall is None else now_wall
        hops, current = [], None
        for ev in self.events:
            if now_wall >= self.visible_at(ev.end):
                hops.append(_event_json(ev) | {"state": "succeeded" if ev.success else "failed"})
            elif now_wall >= self.visible_at(ev.start):
                current = _event_json(ev) | {"state": "in_progress", "success": None, "end": None}
                hops.append(current)
                break
            else:
                break
        done = now_wall >= self.visible_at(self.end)
        status = ("delivered" if self.delivered else "failed") if done else "in_flight"
        return dict(id=self.id, status=status, depart=self.depart.isoformat(),
                    sim_now=min(self.end, self.depart + timedelta(seconds=(now_wall - self.created_wall) * SPEED)).isoformat(),
                    route=self.route, hops=hops, failovers_so_far=sum(1 for h in hops if h["attempt"] > 0 and h["rail"] != REFUND and h["hop"] in self.reroutes),
                    result=(dict(delivered=self.delivered, end=self.end.isoformat(), received=round(self.received, 2),
                                 currency=self.recv_ccy, failovers=self.failovers,
                                 refunded=not self.delivered) if done else None))


def _event_raw(ev: HopEvent) -> dict:
    """Lossless form for storage."""
    return asdict(ev) | {k: getattr(ev, k).isoformat() for k in ("ready", "start", "end")}


def _event_json(ev: HopEvent) -> dict:
    d = asdict(ev)
    for k in ("ready", "start", "end"):
        d[k] = d[k].isoformat()
    for k in ("amount_in", "amount_out", "fee"):
        d[k] = round(d[k], 2)
    return d


class Engine:
    """Everything the API needs, loaded once."""

    def __init__(self, model_dir: Path = ROOT / "models", log_path: Path = ROOT / "data" / "sim" / "hops.parquet",
                 world_seed: int = 7, db_path: Path | None = None):
        self.base = build_world_graph()
        self.fx = FxHistory()
        self.health = OperatorHealth()
        self.pred = None
        if (model_dir / "hop_q90.txt").exists():
            from .ml.features import HealthTracker
            from .ml.predictor import ReplayPredictor
            hops = pd.read_parquet(log_path) if log_path.exists() else None
            log_end = hops["end"].max() if hops is not None else datetime.now(timezone.utc)
            self.pred = ReplayPredictor(model_dir, health=HealthTracker(hops), log_end=log_end)
        self.world_seed = world_seed
        self._worlds: dict[int, HiddenWorld] = {}
        self.store = Store(db_path or DB_PATH)
        self._seen = 0  # last hop event already fed to the health posterior
        self.lock = threading.Lock()
        self.world_lock = threading.Lock()
        self.metrics = dict(quotes=0)
        self.quote_ms: list[float] = []

    def sync_health(self) -> None:
        """Learn from hops finished by any worker (or before a restart)."""
        with self.lock:
            for seq, op, finished, success in self.store.outcomes_after(self._seen):
                if op != "own-account":
                    self.health.observe(op, datetime.fromisoformat(finished), not success)
                self._seen = seq

    def graph_on(self, day: date) -> Graph:
        return self.base.with_rates(self.fx.rates_on(min(day, FX_LAST)))

    def world_for(self, t: datetime) -> HiddenWorld:
        block = int(t.timestamp() // (30 * 86400))  # one hidden world per 30-day block, 40 days long
        if block not in self._worlds:
            start = datetime.fromtimestamp(block * 30 * 86400, timezone.utc)
            self._worlds[block] = HiddenWorld.generate(self.base, start, start + timedelta(days=40),
                                                       seed=self.world_seed + block)
        return self._worlds[block]

    def quote(self, q: QuoteRequest) -> tuple[dict, list[Route], Graph, Compliance, datetime]:
        t0 = time.perf_counter()
        depart = (q.depart or datetime.now(timezone.utc))
        if depart.tzinfo is None:
            depart = depart.replace(tzinfo=ZoneInfo(COUNTRIES[q.origin].tz))
        depart = depart.astimezone(timezone.utc)
        g = self.graph_on(depart.date())
        rules = Compliance(kyc_tier=q.kyc)
        deadline = depart + timedelta(hours=q.deadline_hours) if q.deadline_hours else None
        if self.pred is not None:
            routes = candidate_routes(g, q.origin, q.destination, q.amount, depart, rules, self.pred)
        else:
            routes = find_routes(g, q.origin, q.destination, q.amount, depart, rules)
        routes.sort(key=lambda r: (r.arrive, r.cost_usd))
        profiles: list[RiskProfile] | None = None
        rec = None
        if routes and self.pred is not None:
            self.sync_health()
            with self.lock:
                sampler = self.health.sampler(depart)
            profiles = profile_routes(g, routes, depart, self.pred, deadline, n=MC_SAMPLES, seed=0,
                                      fail_sampler=sampler)
            if deadline is not None:
                rec = routes.index(pick_chance_constrained(profiles, q.confidence).route)
            else:  # no deadline: cheapest route among those that deliver in 97% of samples, else most reliable
                ok = [i for i, p in enumerate(profiles) if p.p_success >= 0.97]
                rec = (min(ok, key=lambda i: routes[i].cost_usd) if ok
                       else max(range(len(routes)), key=lambda i: profiles[i].p_success))
        elif routes:
            r = pick(routes, "deadline", deadline=deadline) if deadline else None
            rec = routes.index(r or pick(routes, "balanced", 2.0))
        out = dict(origin=q.origin, destination=q.destination, amount=q.amount,
                   currency=COUNTRIES[q.origin].currency, depart=depart.isoformat(),
                   deadline=deadline.isoformat() if deadline else None, confidence=q.confidence,
                   model="lightgbm+cqr+monte-carlo+bandit" if self.pred is not None else "static-priors",
                   recommended=rec, routes=[self._route_json(g, r, None if profiles is None else profiles[i])
                                            for i, r in enumerate(routes)])
        if q.explain and self.pred is not None and rec is not None:
            out["explanation"] = self._explain(g, routes[rec], depart)
        ms = (time.perf_counter() - t0) * 1000
        with self.lock:
            self.metrics["quotes"] += 1
            self.quote_ms.append(ms)
            del self.quote_ms[:-5000]
        out["latency_ms"] = round(ms, 1)
        return out, routes, g, rules, depart

    def _route_json(self, g: Graph, r: Route, p: RiskProfile | None) -> dict:
        d = dict(rails=r.rails, received=round(r.received, 2), currency=r.recv_ccy,
                 cost_usd=round(r.cost_usd, 2), cost_pct=round(r.cost_pct, 3),
                 planned_arrival=r.arrive.isoformat(), planned_hours=round(r.duration.total_seconds() / 3600, 2),
                 hops=[dict(rail=h.edge.kind, provider=h.edge.provider, src=h.edge.src, dst=h.edge.dst,
                            src_label=g.nodes[h.edge.src].label, dst_label=g.nodes[h.edge.dst].label,
                            start=h.start.isoformat(), arrive=h.arrive.isoformat(),
                            fee=round(h.fee, 2), ccy_in=h.ccy_in, ccy_out=h.ccy_out,
                            fx_rate=h.fx_rate, amount_out=round(h.amount_out, 2))
                       for h in r.hops if h.edge.kind not in ("debit", "credit")])
        if p is not None:
            d["risk"] = dict(p_success=round(p.p_success, 4),
                             p_on_time=None if p.p_on_time is None else round(p.p_on_time, 4),
                             arrival_p50=p.arrival_p50.isoformat() if p.arrival_p50 else None,
                             arrival_p90=p.arrival_p90.isoformat() if p.arrival_p90 else None)
        return d

    def _explain(self, g: Graph, r: Route, depart: datetime) -> list[dict]:
        from .ml.explain import explain_hops
        hops = [(h.edge, h.start, g.to_usd(h.amount_in, h.ccy_in), j)
                for j, h in enumerate(r.hops) if h.edge.kind not in ("debit", "credit")]
        if not hops:
            return []
        X = self.pred.frame(g, hops, self.pred.map_time(depart))
        reasons = explain_hops(self.pred, X)
        return [dict(rail=e.kind, reasons=rs) for (e, *_), rs in zip(hops, reasons)]

    def send(self, t: TransferRequest, idem_key: str | None = None) -> tuple[Transfer, bool]:
        """Create a transfer, or return the one this Idempotency-Key already created."""
        body = t.model_dump(mode="json")
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        hit = self.store.find_key(idem_key, digest)
        if hit:
            return self.transfer(hit), False
        quote, routes, g, rules, depart = self.quote(t.model_copy(update=dict(explain=False)))
        if not routes:
            raise HTTPException(422, "no feasible route for this transfer (limits or compliance)")
        idx = quote["recommended"] if t.route is None else t.route
        if not 0 <= idx < len(routes):
            raise HTTPException(422, f"route must be between 0 and {len(routes) - 1}")
        r = routes[idx]
        with self.world_lock:  # the simulated world carries one random generator
            x = execute(g, self.world_for(depart), r, depart, r.send_usd, seed=int(uuid.uuid4().int % 2**31),
                        origin=t.origin, destination=t.destination, rules=rules,
                        max_failovers=2 if t.failover else 0)
        end = x.end
        if not x.delivered:  # nothing left to try: whoever holds the money returns it to the sender's bank
            last, bank = x.events[-1], (x.events[0].dst if x.events[0].rail == "debit" else x.events[0].src)
            if last.src not in (bank, x.events[0].src):
                paid = next(e.amount_in for e in x.events if e.src == bank)
                end = x.end + timedelta(minutes=REFUND_MINUTES)
                x.events.append(HopEvent(len(x.events), f"{last.src}->{bank}[{REFUND}]", REFUND, last.provider,
                                         "own-account", last.src, bank, x.end, x.end, end, True, last.amount_in,
                                         paid, last.ccy_in, g.nodes[bank].currency, last.attempt))
        tr = Transfer(uuid.uuid4().hex[:12], body, quote["routes"][idx] | {"index": idx},
                      depart, time.time(), x.delivered, end, x.received, x.recv_ccy, x.failovers, x.events)
        # computing the transfer has no side effects, so losing the race on a key just discards this copy
        tid, created = self.store.create(tr.id, tr.record(), tr.events, _event_raw, tr.delivered, tr.failovers,
                                         digest, idem_key)
        return (tr, True) if created else (self.transfer(tid), False)

    def transfer(self, tid: str) -> Transfer | None:
        found = self.store.load(tid)
        return None if found is None else Transfer.from_record(*found)


app = FastAPI(title="RemitRoute", version="1.0.0",
              description="Cheapest cross-border route that still arrives on time, with live hop tracking.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_engine: Engine | None = None
_engine_lock = threading.Lock()


def engine() -> Engine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine()
        return _engine


@app.get("/healthz")
def healthz():
    e = engine()
    ready = bool(os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY"))
    return dict(ok=True, assistant=ready, models=e.pred is not None, nodes=len(e.base.nodes), edges=len(e.base.edges),
                speed=SPEED)


@app.get("/v1/countries")
def countries():
    return [dict(code=c.code, name=c.name, currency=c.currency, tz=c.tz) for c in COUNTRIES.values()]


@app.post("/v1/quotes")
def create_quote(q: QuoteRequest):
    return engine().quote(q)[0]


def visitor(request: Request) -> str:
    """The caller's address. Vercel sets x-real-ip itself; elsewhere a caller could forge it, so it is ignored."""
    if os.environ.get("VERCEL"):
        return request.headers.get("x-real-ip", "unknown")
    return request.client.host if request.client else "unknown"


@app.post("/v1/assistant")
def ask_assistant(body: AssistantRequest, request: Request):
    """Plain-language quotes. The model reads the request and explains; the engine routes. Cannot send money."""
    from .assistant import Assistant, LLMClient, LLMError, LLMNotConfigured
    try:
        clients = [LLMClient(timeout=20, max_retries=1)]
        if FALLBACK_MODEL and FALLBACK_MODEL != clients[0].model:
            clients.append(LLMClient(model=FALLBACK_MODEL, timeout=20, max_retries=1))
    except LLMNotConfigured as e:
        raise HTTPException(503, str(e)) from None
    wait = ASK_LIMITS.wait(visitor(request))
    if wait:
        raise HTTPException(429, "too many questions, please wait a little", {"Retry-After": str(math.ceil(wait))})
    messages = [m.model_dump() for m in body.messages]
    for llm in clients:
        try:
            r = Assistant(engine(), llm).ask(messages)
            break
        except LLMError as e:
            log.warning("assistant, %s: %s", llm.model, e)  # may name the account, so callers do not see it
    else:
        raise HTTPException(502, "the language model is unavailable, try again shortly")
    return dict(reply=r.text, source=r.source, model=llm.model, request=r.request, quote=r.quote,
                tool_calls=r.tool_calls, unsupported_figures=r.unsupported_figures, usage=r.usage)


@app.post("/v1/transfers", status_code=201)
def create_transfer(t: TransferRequest, response: Response,
                    idempotency_key: str | None = Header(None, min_length=1, max_length=255)):
    try:
        tr, created = engine().send(t, idempotency_key)
    except IdempotencyConflict:
        raise HTTPException(409, "this Idempotency-Key was already used with a different request") from None
    if not created:
        response.status_code = 200
        response.headers["Idempotent-Replayed"] = "true"
    return tr.view()


@app.get("/v1/transfers/{tid}")
def get_transfer(tid: str):
    tr = engine().transfer(tid)
    if tr is None:
        raise HTTPException(404, "unknown transfer")
    return tr.view()


@app.get("/v1/transfers/{tid}/events")
async def transfer_events(tid: str):
    tr = engine().transfer(tid)
    if tr is None:
        raise HTTPException(404, "unknown transfer")

    async def stream():
        for ev in tr.events:
            for kind, at in (("hop_started", ev.start), ("hop_finished", ev.end)):
                wait = tr.visible_at(at) - time.time()
                if wait > 0:
                    await asyncio.sleep(wait)
                body = _event_json(ev) | ({"state": "succeeded" if ev.success else "failed"}
                                          if kind == "hop_finished" else {"state": "in_progress"})
                yield f"event: {kind}\ndata: {json.dumps(body)}\n\n"
        wait = tr.visible_at(tr.end) - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        yield f"event: done\ndata: {json.dumps(tr.view()['result'])}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/v1/transfers/{tid}/ledger")
def transfer_ledger(tid: str):
    """Double-entry postings in minor units. Entries with a later `effective` time have not happened yet."""
    e = engine()
    if e.transfer(tid) is None:
        raise HTTPException(404, "unknown transfer")
    return e.store.ledger(tid)


@app.get("/v1/ledger/check")
def ledger_check():
    return engine().store.check()


@app.get("/v1/operators")
def operators(at: datetime | None = None):
    e = engine()
    e.sync_health()
    now = (at or datetime.now(timezone.utc))
    with e.lock:
        ops = sorted(e.health._extra)
        rows = []
        for op in ops:
            p = e.health.posterior(op, now, 0.01)
            rows.append(dict(operator=op, hops_in_window=p.n, failures_in_window=p.failures,
                             fail_rate_posterior_mean=round(p.mean, 4)))
    return dict(window_minutes=e.health.window.total_seconds() / 60, operators=rows)


@app.get("/metrics")
def metrics():
    e = engine()
    with e.lock:
        ms = np.array(e.quote_ms) if e.quote_ms else np.array([np.nan])
        return e.metrics | e.store.counts() | dict(quote_ms_p50=float(np.nanpercentile(ms, 50)),
                                quote_ms_p99=float(np.nanpercentile(ms, 99)))


if (ROOT / "web").is_dir():  # the demo page, at /; must stay last so it cannot shadow the API
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")


def main() -> None:
    import uvicorn
    uvicorn.run("remitroute.service:app", host=os.environ.get("HOST", "0.0.0.0"),
                port=int(os.environ.get("PORT", "8000")))
