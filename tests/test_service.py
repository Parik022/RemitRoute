"""HTTP API (needs the trained models in models/, which are committed)."""
import os
import tempfile
from pathlib import Path

import pytest

os.environ["REMITROUTE_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")
os.environ["REMITROUTE_SPEED"] = "1e9"  # replay instantly
pytest.importorskip("fastapi")
if not (Path(__file__).resolve().parents[1] / "models" / "hop_q90.txt").exists():
    pytest.skip("trained models not present", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from remitroute import service  # noqa: E402

service.SPEED = 1e9
client = TestClient(service.app)
Q = dict(origin="US", destination="JP", amount=2000, depart="2027-01-11T15:00:00-05:00", deadline_hours=24)


def test_healthz():
    r = client.get("/healthz").json()
    assert r["ok"] and r["models"] and r["edges"] > 900


def test_quote_has_risk_and_pick():
    q = client.post("/v1/quotes", json=Q).json()
    assert q["routes"] and q["recommended"] is not None
    best = q["routes"][q["recommended"]]
    assert best["risk"]["p_on_time"] >= 0.9 or all(r["risk"]["p_on_time"] <= best["risk"]["p_on_time"]
                                                   for r in q["routes"])
    cheaper_ok = [r for r in q["routes"] if r["cost_usd"] < best["cost_usd"] and r["risk"]["p_on_time"] >= 0.9]
    assert not cheaper_ok
    assert q["explanation"] and q["explanation"][0]["reasons"]


def test_bad_country_is_422():
    assert client.post("/v1/quotes", json=Q | {"origin": "XX"}).status_code == 422


def test_transfer_lifecycle_and_events():
    t = client.post("/v1/transfers", json=Q).json()
    v = client.get(f"/v1/transfers/{t['id']}").json()
    assert v["status"] in ("delivered", "failed") and v["result"] is not None
    assert v["hops"][0]["state"] in ("succeeded", "failed")
    with client.stream("GET", f"/v1/transfers/{t['id']}/events") as s:
        body = "".join(s.iter_text())
    assert "event: hop_started" in body and "event: done" in body
    assert client.get("/v1/transfers/nope").status_code == 404
    m = client.get("/metrics").json()
    assert m["transfers"] >= 1 and m["quotes"] >= 1


def test_idempotent_retry_creates_one_transfer():
    from concurrent.futures import ThreadPoolExecutor
    before = client.get("/metrics").json()["transfers"]
    h = {"Idempotency-Key": "order-1"}
    with ThreadPoolExecutor(8) as ex:
        rs = list(ex.map(lambda _: client.post("/v1/transfers", json=Q, headers=h), range(16)))
    assert len({r.json()["id"] for r in rs}) == 1
    assert sorted(r.status_code for r in rs) == [200] * 15 + [201]
    assert client.get("/metrics").json()["transfers"] == before + 1
    assert client.post("/v1/transfers", json=Q | {"amount": 2001}, headers=h).status_code == 409


def test_transfer_survives_a_new_process():
    t = client.post("/v1/transfers", json=Q).json()
    fresh = service.Engine()  # what a restarted server, or another worker, sees
    assert fresh.transfer(t["id"]).view()["result"] == client.get(f"/v1/transfers/{t['id']}").json()["result"]
    fresh.sync_health()
    assert fresh.health._extra


def test_ledger_reconciles():
    t = client.post("/v1/transfers", json=Q | {"destination": "MX"}).json()
    rows = client.get(f"/v1/transfers/{t['id']}/ledger").json()
    assert rows and all(isinstance(r["amount"], int) for r in rows)
    assert client.get("/v1/ledger/check").json()["ok"]


def test_page_is_served_without_hiding_the_api():
    assert "RemitRoute" in client.get("/").text
    assert client.get("/data/meta.json").json()["countries"]
    assert client.get("/healthz").json()["ok"]
    assert client.get("/docs").status_code == 200
