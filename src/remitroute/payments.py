"""Durable transfers: a double-entry ledger, idempotent creation, restart safety.

Everything about a transfer (its record, hop events and ledger postings) is written to
SQLite in one transaction, so a crash leaves either all of it or none of it.

Ledger
  * amounts are integers in minor units (cents, yen, micro-USDC), never floats
  * a journal is one money movement; its postings sum to zero in every currency
  * a currency conversion goes through an FX book, so it balances in both currencies
  * postings are append-only (triggers reject UPDATE and DELETE); a refund is recorded as
    the exact negation of the journals it undoes

Idempotency
  A client that times out retries with the same Idempotency-Key. The key is UNIQUE in the
  database, so however many retries race, one transfer exists and all of them receive it.
  Reusing a key with a different body is an error.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .failover import REFUND, HopEvent

MINOR_DIGITS = {"JPY": 0, "USDC": 6}  # every other currency has 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS transfers (
  id TEXT PRIMARY KEY, idem_key TEXT UNIQUE, body_hash TEXT NOT NULL, record TEXT NOT NULL,
  delivered INTEGER NOT NULL, failovers INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, transfer_id TEXT NOT NULL REFERENCES transfers(id),
  operator TEXT NOT NULL, finished TEXT NOT NULL, success INTEGER NOT NULL, record TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_transfer ON events(transfer_id, seq);
CREATE TABLE IF NOT EXISTS postings (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, transfer_id TEXT NOT NULL REFERENCES transfers(id),
  journal INTEGER NOT NULL, memo TEXT NOT NULL, account TEXT NOT NULL, currency TEXT NOT NULL,
  amount INTEGER NOT NULL, effective TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS postings_transfer ON postings(transfer_id, journal);
CREATE TRIGGER IF NOT EXISTS postings_no_update BEFORE UPDATE ON postings
  BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS postings_no_delete BEFORE DELETE ON postings
  BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""


class IdempotencyConflict(Exception):
    """The key was already used for a different request."""


def to_minor(amount: float, currency: str) -> int:
    return round(amount * 10 ** MINOR_DIGITS.get(currency, 2))


@dataclass(frozen=True)
class Posting:
    journal: int
    memo: str
    account: str
    currency: str
    amount: int  # minor units; positive = money into the account
    effective: datetime


def postings_for(events: list[HopEvent]) -> list[Posting]:
    """Turn a transfer's hop events into balanced journals. Failed hops move nothing."""
    if not events:
        return []
    out: list[Posting] = []
    n = 0

    def journal(memo: str, at: datetime, legs: list[tuple[str, str, int]]) -> list[Posting]:
        nonlocal n
        rows = [Posting(n, memo, acc, ccy, amt, at) for acc, ccy, amt in legs if amt]
        n += 1
        out.extend(rows)
        return rows

    e0 = events[0]
    a0 = to_minor(e0.amount_in, e0.ccy_in)
    journal("funding", e0.ready, [("EXTERNAL", e0.ccy_in, -a0), (e0.src, e0.ccy_in, a0)])
    since_bank: list[list[Posting]] = []  # journals a refund would have to undo
    for e in events:
        if e.rail == REFUND:
            for j in reversed(since_bank):
                journal(f"refund of {j[0].memo}", e.end, [(p.account, p.currency, -p.amount) for p in reversed(j)])
            since_bank = []
            continue
        if not e.success:
            continue
        ain, aout = to_minor(e.amount_in, e.ccy_in), to_minor(e.amount_out, e.ccy_out)
        if e.ccy_in == e.ccy_out:
            legs = [(e.src, e.ccy_in, -ain), (e.dst, e.ccy_out, aout), (f"FEES:{e.provider}", e.ccy_in, ain - aout)]
        else:
            net = ain - to_minor(e.fee, e.ccy_in)
            legs = [(e.src, e.ccy_in, -ain), (f"FEES:{e.provider}", e.ccy_in, ain - net),
                    (f"FX:{e.provider}", e.ccy_in, net),
                    (f"FX:{e.provider}", e.ccy_out, -aout), (e.dst, e.ccy_out, aout)]
        rows = journal(e.rail, e.end, legs)
        if e.rail != "debit" and rows:
            since_bank.append(rows)
    return out


class Store:
    """SQLite store, safe to share between threads and between worker processes."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    @property
    def db(self) -> sqlite3.Connection:
        if not hasattr(self._local, "db"):
            self._local.db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        return self._local.db

    def create(self, tid: str, record: dict, events: list[HopEvent], event_json, delivered: bool, failovers: int,
               body_hash: str, idem_key: str | None = None) -> tuple[str, bool]:
        """Write a transfer once. Returns (transfer id, created); a repeated key returns the first id."""
        db = self.db
        db.execute("BEGIN IMMEDIATE")  # one writer at a time, so check-then-insert cannot race
        try:
            hit = self.find_key(idem_key, body_hash)
            if hit:
                db.execute("ROLLBACK")
                return hit, False
            db.execute("INSERT INTO transfers VALUES (?,?,?,?,?,?)",
                       (tid, idem_key, body_hash, json.dumps(record), delivered, failovers))
            db.executemany("INSERT INTO events (transfer_id, operator, finished, success, record) VALUES (?,?,?,?,?)",
                           [(tid, e.operator, e.end.isoformat(), e.success, json.dumps(event_json(e))) for e in events])
            db.executemany("INSERT INTO postings (transfer_id, journal, memo, account, currency, amount, effective) "
                           "VALUES (?,?,?,?,?,?,?)",
                           [(tid, p.journal, p.memo, p.account, p.currency, p.amount, p.effective.isoformat())
                            for p in postings_for(events)])
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        return tid, True

    def find_key(self, idem_key: str | None, body_hash: str) -> str | None:
        if idem_key is None:
            return None
        row = self.db.execute("SELECT id, body_hash FROM transfers WHERE idem_key=?", (idem_key,)).fetchone()
        if row and row[1] != body_hash:
            raise IdempotencyConflict(idem_key)
        return row[0] if row else None

    def load(self, tid: str) -> tuple[dict, list[dict]] | None:
        row = self.db.execute("SELECT record FROM transfers WHERE id=?", (tid,)).fetchone()
        if row is None:
            return None
        evs = self.db.execute("SELECT record FROM events WHERE transfer_id=? ORDER BY seq", (tid,)).fetchall()
        return json.loads(row[0]), [json.loads(e[0]) for e in evs]

    def ledger(self, tid: str) -> list[dict]:
        cur = self.db.execute("SELECT journal, memo, account, currency, amount, effective FROM postings "
                              "WHERE transfer_id=? ORDER BY seq", (tid,))
        return [dict(zip([c[0] for c in cur.description], r)) for r in cur]

    def outcomes_after(self, seq: int) -> list[tuple[int, str, str, int]]:
        return self.db.execute("SELECT seq, operator, finished, success FROM events WHERE seq>? ORDER BY seq",
                               (seq,)).fetchall()

    def counts(self) -> dict:
        n, d, f = self.db.execute("SELECT COUNT(*), COALESCE(SUM(delivered),0), COALESCE(SUM(failovers),0) "
                                  "FROM transfers").fetchone()
        return dict(transfers=n, delivered=d, failed=n - d, failovers=f)

    def check(self) -> dict:
        """Reconcile: every journal balances, and settled money sits with the receiver or the sender only."""
        unbalanced = self.db.execute("SELECT COUNT(*) FROM (SELECT 1 FROM postings GROUP BY transfer_id, journal, "
                                     "currency HAVING SUM(amount)<>0)").fetchone()[0]
        # final position of each transfer, ignoring fee, FX and funding accounts
        rows = self.db.execute("SELECT p.transfer_id, t.delivered, p.account, SUM(p.amount) FROM postings p "
                               "JOIN transfers t ON t.id=p.transfer_id WHERE p.account NOT LIKE 'FEES:%' "
                               "AND p.account NOT LIKE 'FX:%' AND p.account<>'EXTERNAL' "
                               "GROUP BY p.transfer_id, p.account HAVING SUM(p.amount)<>0").fetchall()
        held: dict[str, list[tuple[int, str, int]]] = {}
        for tid, delivered, acc, amt in rows:
            held.setdefault(tid, []).append((delivered, acc, amt))
        stranded = [tid for tid, h in held.items()
                    if len(h) != 1 or h[0][2] < 0
                    or not h[0][1].startswith("RECEIVER:" if h[0][0] else ("SENDER:", "BANK1:"))]
        n = self.db.execute("SELECT COUNT(*) FROM transfers").fetchone()[0]
        return dict(ok=not unbalanced and not stranded and len(held) == n, transfers=n,
                    unbalanced_journals=unbalanced, stranded_transfers=stranded[:20])
