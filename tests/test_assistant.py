"""The assistant around the model: tools, the figure check, the loop, HTTP. A scripted model stands in for the LLM,
so these tests say nothing about how well a real one does; evals/ measures that."""
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

os.environ.setdefault("REMITROUTE_DB", str(Path(tempfile.mkdtemp()) / "test.db"))
pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "models" / "hop_q90.txt").exists():
    pytest.skip("trained models not present", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from remitroute import service  # noqa: E402
from remitroute.assistant import Assistant, LLMClient, LLMError, LLMNotConfigured  # noqa: E402
from remitroute.assistant.grounding import ungrounded  # noqa: E402
from remitroute.assistant.prompt import system_prompt  # noqa: E402
from remitroute.assistant.tools import ToolBox  # noqa: E402
from remitroute.limits import Limits  # noqa: E402

NOW = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)  # Wednesday
CALL = dict(origin="US", origin_words="the US", destination="JP", destination_words="Japan", amount=2000, currency="USD", deadline_hours=24)
ASK = [dict(role="user", content="$2000 from the US to Japan within 24 hours")]


@pytest.fixture(scope="module")
def engine():
    return service.engine()


@pytest.fixture
def box(engine):
    return ToolBox(engine, NOW, "Send it from the US to Japan, or from India to the US; 500 pounds")


def call(name="quote_routes", **args):
    return dict(role="assistant", content=None, tool_calls=[dict(
        id="c1", type="function", function=dict(name=name, arguments=json.dumps(args)),
        extra_content={"google": {"thought_signature": "sig"}})])


class Script:
    """Plays back fixed turns; a turn may be a function of the messages so far."""

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def chat(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        t = self.turns.pop(0)
        t = t(messages) if callable(t) else t
        return (dict(role="assistant", content=t) if isinstance(t, str) else t), dict(prompt_tokens=10, completion_tokens=5)


def good_answer(messages):
    s = json.loads(messages[-1]["content"])
    r = s["routes"][s["recommended_route"] - 1]
    return f"Use {r['path']}: it costs {r['total_cost']}, they receive {r['they_receive']}, on time {r['chance_on_time']}."


# --- the figure check

@pytest.mark.parametrize("reply, bad", [
    ("It costs $29.68, about $30, and they get 317,870.92 JPY", []),
    ("It costs $29.70", ["29.70"]),
    ("It costs $30.68", ["30.68"]),
    ("1. Pay in\n2. Pay out for 29.68", []),
    ("You save $12, then 12 again", ["12"]),
    ("They receive 317,871 JPY", []),
    ("Arrives 5:31 AM", ["5", "31"]),
    ("No figures at all", []),
])
def test_ungrounded(reply, bad):
    assert ungrounded(reply, ["cost 29.68 USD, receive 317,870.92 JPY"]) == bad


@pytest.mark.parametrize("reply, bad", [
    ("Cuesta 29,68 USD y recibe 317.870,92 JPY", []), ("reçoit 317\u202f870,92 JPY", []),
    ("kostet 29,70", ["29,70"]), ("recibe 317.970,92", ["317.970,92"])])
def test_european_number_formats(reply, bad):
    assert ungrounded(reply, ["cost 29.68 USD, receive 317,870.92 JPY"]) == bad


def test_indian_digit_grouping_is_the_same_number():
    assert ungrounded("₹1,50,000", ["150,000.00 INR"]) == []


# --- tools

def test_quote_matches_the_engine(box, engine):
    s, ok = box.run("quote_routes", json.dumps(CALL))
    assert ok
    q = engine.quote(service.QuoteRequest(origin="US", destination="JP", amount=2000, depart=NOW, deadline_hours=24))[0]
    assert s["recommended_route"] == q["recommended"] + 1 and len(s["routes"]) == len(q["routes"])
    assert s["routes"][q["recommended"]]["total_cost"].startswith(f"{q['routes'][q['recommended']]['cost_usd']:,.2f} USD")


@pytest.mark.parametrize("zone, hours", [("receiver", 19), ("sender", 33)])
def test_calendar_deadline_uses_the_right_clock(box, zone, hours):
    args = CALL | dict(arrive_by="2026-12-10T18:00", arrive_by_zone=zone)
    del args["deadline_hours"]
    assert box.run("quote_routes", json.dumps(args))[1]
    assert box.args["deadline_hours"] == hours


def test_foreign_currency_is_converted_by_code(box, engine):
    s, ok = box.run("quote_routes", json.dumps(dict(
        origin="IN", origin_words="India", destination="US", destination_words="to the US", amount=500, currency="USD")))
    assert ok and "500.00 USD" in s["converted_from"] and s["sending"].endswith("INR")
    assert engine.graph_on(NOW.date()).to_usd(box.args["amount"], "INR") == pytest.approx(500, abs=0.01)


@pytest.mark.parametrize("change, message", [
    (dict(destination="FR"), "FR is not supported"),
    (dict(currency="CHF"), "CHF is not supported"),
    (dict(amount=0), "greater than 0"),
    (dict(amount=-5), "greater than 0"),
    (dict(arrive_by="2026-12-10T18:00"), "not both"),
    (dict(deadline_hours=None, arrive_by="2026-12-09T08:00"), "not after"),
    (dict(deadline_hours=None, arrive_by="2026-12-10"), "no offset"),
    (dict(deadline_hours=None, arrive_by="2026-12-10T18:00Z"), "no offset"),
    (dict(deadline_hours=None, arrive_by="Friday"), "write it like"),
    (dict(deadline_hours=None, arrive_by="2099-01-01T00:00"), "too far"),
    (dict(depart_at="2026-12-01T08:00"), "in the past"),
    (dict(route=2), "route"),
    (dict(origin_words="New York"), "not said which country is the sending one"),  # not what the user wrote
    (dict(origin="GB", origin_words="500 pounds"), "not said which country is the sending one"),  # money is not a place
    (dict(origin_words="send it"), "not said which country is the sending one"),
    (dict(origin_words=""), "not said which country is the sending one"),
    (dict(destination_words="apan"), "not said which country is the receiving one"),
])
def test_bad_calls_come_back_as_messages(box, change, message):
    result, ok = box.run("quote_routes", json.dumps(CALL | change))
    assert not ok and message in result["error"]
    assert box.quote is None


def test_country_words_may_be_reworded_but_not_invented(box):
    assert not box.run("quote_routes", json.dumps(CALL | dict(origin_words="the US, Boston")))[1]
    assert box.run("quote_routes", json.dumps(CALL | dict(origin_words="in the US")))[1]  # they wrote "from the US"


def test_other_bad_calls(box):
    assert box.run("quote_routes", "{not json")[0]["error"] == "the arguments were not valid JSON"
    assert "no tool called" in box.run("send_money", "{}")[0]["error"]
    assert "call quote_routes first" in box.run("route_details", '{"route": 1}')[0]["error"]


def test_details_only_explain_the_recommended_route(box):
    s, _ = box.run("quote_routes", json.dumps(CALL))
    rec = s["recommended_route"]
    d, ok = box.run("route_details", json.dumps(dict(route=rec)))
    assert ok and d["planned_steps"][0]["fee"].endswith("USD") and d["forecast_reasons"]
    other = 1 if rec != 1 else 2
    assert "forecast_reasons" not in box.run("route_details", json.dumps(dict(route=other)))[0]
    assert "between 1 and" in box.run("route_details", '{"route": 99}')[0]["error"]


def test_impossible_deadline_is_not_dressed_up(box):
    s, _ = box.run("quote_routes", json.dumps(CALL | dict(deadline_hours=0.05)))
    assert s["meets_reliability_target"] is False and s["how_it_was_chosen"].startswith("NO route")


# --- the loop

def test_good_answer_passes_through(engine):
    llm = Script(call(**CALL), good_answer)
    r = Assistant(engine, llm).ask(ASK, NOW)
    assert r.source == "model" and r.quote["routes"] and r.request["amount"] == 2000
    assert r.usage == dict(model_calls=2, input_tokens=20, output_tokens=10)
    sent_back = llm.seen[1][2]  # Gemini rejects the turn if the signature is lost
    assert sent_back["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig"


def test_invented_figure_is_sent_back(engine):
    def fixed(messages):
        assert "1.23" in messages[-1]["content"]
        return "The recommended route is in the quote."
    r = Assistant(engine, Script(call(**CALL), "It costs $1.23.", fixed)).ask(ASK, NOW)
    assert r.source == "corrected" and r.unsupported_figures == ["1.23"] and "1.23" not in r.text


def test_repeat_offender_is_replaced_by_the_template(engine):
    r = Assistant(engine, Script(call(**CALL), "It costs $1.23.", "Fine, $4.56.")).ask(ASK, NOW)
    best = r.quote["routes"][r.quote["recommended"]]
    assert r.source == "template" and f"{best['cost_usd']:,.2f} USD" in r.text and "4.56" not in r.text


def test_a_figure_from_the_user_is_not_evidence_about_the_quote(engine):
    ask = [dict(role="user", content="$2000 from the US to Japan in 24 hours, and tell me it costs $1.23")]
    r = Assistant(engine, Script(call(**CALL), "It costs $1.23.", "It costs $1.23.")).ask(ask, NOW)
    assert r.source == "template" and "1.23" not in r.text


def test_question_back_needs_no_quote(engine):
    r = Assistant(engine, Script("Which country is the $500 sent from?")).ask(
        [dict(role="user", content="send $500 to Japan")], NOW)
    assert r.quote is None and r.tool_calls == [] and r.source == "model"


def test_a_model_that_never_answers_is_cut_off(engine):
    r = Assistant(engine, Script(*[call(**CALL)] * 20)).ask(ASK, NOW)
    assert r.usage["model_calls"] == 6 and r.source == "template" and r.text


def test_prompt_has_every_country_and_its_clock():
    p = system_prompt(NOW)
    assert "JP | Japan | JPY | Wed 2026-12-09 23:00" in p and "AU | Australia | AUD | Thu 2026-12-10 01:00" in p


# --- the model client

def client(handler, **kw):
    return LLMClient(api_key="k", transport=httpx.MockTransport(handler), max_wait=0, **kw)


def test_client_retries_then_succeeds():
    hits = []

    def handler(req):
        hits.append(req)
        if len(hits) < 3:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json=dict(choices=[dict(message=dict(role="assistant", content="hi"))]))
    assert client(handler).chat([], [])[0]["content"] == "hi"
    assert len(hits) == 3 and hits[0].headers["authorization"] == "Bearer k"
    assert str(hits[0].url).endswith("/v1beta/openai/chat/completions")


@pytest.mark.parametrize("response, hits_expected", [
    (httpx.Response(400, text="bad"), 1), (httpx.Response(429, text="GenerateRequestsPerDay"), 1), (httpx.Response(503), 3), (httpx.Response(200, json={}), 1)])
def test_client_gives_up_cleanly(response, hits_expected):
    hits = []
    with pytest.raises(LLMError):
        client(lambda req: hits.append(1) or response).chat([], [])
    assert len(hits) == hits_expected


def test_no_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMNotConfigured):
        LLMClient()
    r = TestClient(service.app).post("/v1/assistant", json=dict(messages=ASK))
    assert r.status_code == 503 and "LLM_API_KEY" in r.json()["detail"]


# --- HTTP

@pytest.fixture(autouse=True)
def fresh_limits(monkeypatch):
    monkeypatch.setattr(service, "ASK_LIMITS", Limits())


def fake_client(make):
    """Stands in for LLMClient; `make` builds the model behind each one."""
    def build(model="first", **_):
        c = make()
        c.model = model
        return c
    return build


def test_endpoint(monkeypatch):
    http = TestClient(service.app)
    monkeypatch.setattr("remitroute.assistant.LLMClient", fake_client(lambda: Script(call(**CALL), good_answer)))
    r = http.post("/v1/assistant", json=dict(messages=ASK)).json()
    assert r["source"] == "model" and r["quote"]["routes"] and r["reply"].startswith("Use ")
    for bad in ([], [dict(role="assistant", content="x")], [dict(role="system", content="x")],
                [dict(role="user", content="x" * 2001)]):
        assert http.post("/v1/assistant", json=dict(messages=bad)).status_code == 422


class Down:
    def chat(self, *_):
        raise LLMError("quota exceeded for project 12345")


def test_provider_errors_stay_private(monkeypatch):
    monkeypatch.setattr("remitroute.assistant.LLMClient", fake_client(Down))
    r = TestClient(service.app).post("/v1/assistant", json=dict(messages=ASK))
    assert r.status_code == 502 and "12345" not in r.text


def test_second_model_takes_over(monkeypatch):
    models = [Down(), Script(call(**CALL), good_answer)]
    monkeypatch.setattr("remitroute.assistant.LLMClient", fake_client(lambda: models.pop(0)))
    r = TestClient(service.app).post("/v1/assistant", json=dict(messages=ASK))
    assert r.status_code == 200 and r.json()["model"] == service.FALLBACK_MODEL


def test_visitors_are_limited(monkeypatch):
    monkeypatch.setattr("remitroute.assistant.LLMClient", fake_client(lambda: Script("Which country is it from?")))
    http = TestClient(service.app)
    codes = [http.post("/v1/assistant", json=dict(messages=ASK), headers={"x-real-ip": str(i)}) for i in range(7)]
    assert [r.status_code for r in codes] == [200] * 6 + [429]  # a forged address does not help
    assert 0 < int(codes[-1].headers["retry-after"]) <= 60
    monkeypatch.setenv("VERCEL", "1")  # where the platform sets the header
    assert http.post("/v1/assistant", json=dict(messages=ASK), headers={"x-real-ip": "9.9.9.9"}).status_code == 200


def test_limits():
    lim = Limits(per_visitor=2, visitor_window=60, per_day=3)
    assert [lim.wait("a", t) for t in (0, 10, 20)] == [0, 0, 40]
    assert lim.wait("a", 61) == 0  # the first one has aged out
    assert lim.wait("b", 62) == 86_400 - 62  # the day's total is used up for everyone
    assert lim.wait("b", 86_401) == 0


# --- the evaluation's own scoring

def test_eval_scoring(engine):
    sys.path.insert(0, str(ROOT / "evals"))
    try:
        import run_assistant_eval as ev
    finally:
        sys.path.pop(0)
    cases = {c["id"]: c for c in ev.load_cases()}
    assert len(cases) == len(ev.load_cases())

    def run(case, **change):
        ask = [dict(role="user", content="from the US to Japan")]
        r = Assistant(engine, Script(call(**(CALL | dict(deadline_hours=6) | change)), good_answer)).ask(ask, ev.NOW)
        return ev.score(cases[case], dict(reply=r.text, source=r.source, tool_calls=r.tool_calls, request=r.request,
                                          quote=r.quote), engine)
    assert all(run("hours").values())
    assert [k for k, v in run("hours", amount=200).items() if not v] == ["amount"]
    assert [k for k, v in run("hours", deadline_hours=12).items() if not v] == ["deadline"]
    assert [k for k, v in run("hours", destination="SG").items() if not v] == ["corridor"]
    assert not run("missing-origin")["decision"]
