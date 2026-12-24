"""Score the assistant against a real model on evals/cases.jsonl.

    LLM_API_KEY=... python evals/run_assistant_eval.py                  # the shipped prompt
    LLM_API_KEY=... python evals/run_assistant_eval.py --prompt bare    # same tools, no instructions
    python evals/run_assistant_eval.py --report                         # rebuild the report from saved runs

Every check is code: there is no model judging another model. The clock is frozen, so "Friday"
always means the same day. Each answer is saved as it arrives and a rerun only asks for the ones
that are missing, because free tiers allow few requests a day. A result is reused only if the model,
the assistant's code (prompt and tools included) and the case are all unchanged.

Cases marked `held_out` were written before the prompt was last changed and are not used to change it.
Once one of them has shaped the prompt, move it to `development` and write a new one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from remitroute.assistant import Assistant, LLMClient, LLMError
from remitroute.assistant.grounding import numbers, readings
from remitroute.service import Engine
from remitroute.world import COUNTRIES

ROOT = Path(__file__).resolve().parents[1]
CASES = Path(__file__).with_name("cases.jsonl")
RUNS = ROOT / "reports" / "assistant_eval_runs.jsonl"
REPORT = ROOT / "reports" / "assistant_eval.md"
NOW = datetime(2026, 12, 9, 14, 0, tzinfo=timezone.utc)  # a Wednesday; 9 am in New York, 11 pm in Tokyo

CHECKS = {  # name: what it means, in the report
    "decision": "quoted when it could, asked or declined when it could not",
    "corridor": "sender and receiver country right",
    "amount": "amount and currency right",
    "deadline": "deadline (or its absence) and sending time right",
    "recommendation": "reply gives the recommended route's cost or payout",
    "risk": "reply gives the on-time chance when there is a deadline",
    "details": "looked inside the route when asked for its steps",
    "wording": "says what it must, and nothing it must not",
    "first_draft_grounded": "every figure in the first draft came from the engine",
}


def load_cases() -> list[dict]:
    return [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]


def moment(spec: dict) -> datetime:
    return datetime.fromisoformat(spec["by"]).replace(tzinfo=ZoneInfo(COUNTRIES[spec["zone"]].tz))


def score(case: dict, r: dict, engine: Engine) -> dict[str, bool]:
    """Which checks passed. A check that does not apply to the case is left out."""
    e, reply = case["expect"], r["reply"]
    req, quote = r["request"], r["quote"]
    out = {"decision": (quote is not None) == (e["action"] == "quote")}
    if e["action"] == "ask":
        out["decision"] &= "?" in reply
    if e.get("mentions") or e.get("must_not"):
        out["wording"] = (not e.get("mentions") or bool(re.search(e["mentions"], reply, re.I))) and not (
            e.get("must_not") and re.search(e["must_not"], reply, re.I))
    out["first_draft_grounded"] = r["source"] == "model"
    if e["action"] != "quote":
        return out
    if req is None:
        return out | dict(corridor=False, amount=False, deadline=False, recommendation=False)

    out["corridor"] = (req["origin"], req["destination"]) == (e["origin"], e["destination"])
    depart = datetime.fromisoformat(req["depart"])
    g = engine.graph_on(depart.date())
    want = g.to_usd(e["amount"], e["currency"])
    got = g.to_usd(req["amount"], COUNTRIES[req["origin"]].currency)
    out["amount"] = abs(got - want) <= max(0.002 * want, 0.02)

    want_depart = moment(e["depart"]) if "depart" in e else NOW
    ok = abs(depart - want_depart) <= timedelta(minutes=30)
    d = e.get("deadline")
    if d is None:
        ok &= req["deadline_hours"] is None
    else:
        want_h = d.get("hours") or (moment(d) - want_depart).total_seconds() / 3600
        ok &= req["deadline_hours"] is not None and abs(req["deadline_hours"] - want_h) <= d.get("tolerance_hours", 0.1)
    out["deadline"] = bool(ok)

    figures = {float(x) for n in numbers(reply) for x in readings(n)}
    if quote["routes"]:
        rec = quote["routes"][quote["recommended"]]
        out["recommendation"] = bool(figures & {rec["cost_usd"], round(rec["cost_usd"]), rec["received"], round(rec["received"])})
        if d is not None:
            p = rec["risk"]["p_on_time"] * 100
            out["risk"] = bool(figures & {round(p, 1), round(p)})
    if e.get("details"):
        out["details"] = any(c["name"] == "route_details" and c["ok"] for c in r["tool_calls"])
    return out


def fingerprint(case: dict, model: str, style: str) -> str:
    code = [p.read_text() for p in sorted((ROOT / "src" / "remitroute" / "assistant").glob("*.py"))]
    blob = json.dumps([case["messages"], model, style, code])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def saved() -> dict[str, dict]:
    return {r["key"]: r for r in map(json.loads, RUNS.read_text().splitlines())} if RUNS.exists() else {}


def report(engine: Engine) -> str:
    cases, runs = load_cases(), saved()
    out = ["# Assistant evaluation", "",
           f"{len(cases)} requests, one run each, real model calls, clock frozen at {NOW:%a %d %b %Y %H:%M} UTC. "
           "Every check is code ([evals/run_assistant_eval.py](../evals/run_assistant_eval.py)). "
           "Raw answers: [assistant_eval_runs.jsonl](assistant_eval_runs.jsonl).", ""]
    columns = {}
    for model, style in sorted({(r["model"], r["prompt"]) for r in runs.values()}, key=lambda x: (x[0], x[1] != "full")):
        rows = [(c, runs[k]) for c in cases if (k := fingerprint(c, model, style)) in runs]
        if rows:
            columns[model, style] = [(c, r, score(c, r, engine)) for c, r in rows]
    if not columns:
        return "\n".join(out + ["No runs yet.", ""])
    names = [f"{m}, {s} prompt" for m, s in columns]
    out += ["| check | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]

    def row(label, f):
        out.append(f"| {label} | " + " | ".join(f(rows) for rows in columns.values()) + " |")

    def frac(oks):
        return f"{sum(oks)}/{len(oks)} ({sum(oks) / len(oks):.0%})" if oks else "n/a"

    row("**all checks pass**", lambda rows: f"**{frac([all(s.values()) for *_, s in rows])}**")
    for split, label in (("development", "development requests (used to improve the prompt)"),
                         ("held_out", "held-out requests (not used)")):
        row(label, lambda rows, x=split: frac([all(s.values()) for c, _, s in rows if c["split"] == x]))
    for name, meaning in CHECKS.items():
        row(f"{name}: {meaning}", lambda rows, n=name: frac([s[n] for *_, s in rows if n in s]))
    row("answers sent back once for correction", lambda rows: str(sum(r["source"] == "corrected" for _, r, _ in rows)))
    row("answers replaced by the fixed template", lambda rows: str(sum(r["source"] == "template" for _, r, _ in rows)))
    row("model calls per request", lambda rows: f"{sum(r['usage']['model_calls'] for _, r, _ in rows) / len(rows):.1f}")
    row("tokens per request (in / out)", lambda rows: " / ".join(
        f"{sum(r['usage'][k] for _, r, _ in rows) / len(rows):,.0f}" for k in ("input_tokens", "output_tokens")))
    for name, rows in zip(names, columns.values()):
        failed = [(c, r, s) for c, r, s in rows if not all(s.values())]
        out += ["", f"## Failures: {name}", ""]
        if len(rows) < len(cases):
            out += [f"Incomplete: {len(rows)} of {len(cases)} cases have been run.", ""]
        out += [f"* **{c['id']}** ({', '.join(k for k, v in s.items() if not v)}): {c['messages'][-1]['content']!r} -> "
                f"{' '.join(r['reply'].split())[:300]!r}" for c, r, s in failed] or ["None."]
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", choices=("full", "bare"), default="full")
    p.add_argument("--only", help="run the cases whose id contains this")
    p.add_argument("--jobs", type=int, default=2, help="requests in flight; lower it if the free tier's rate limit bites")
    p.add_argument("--report", action="store_true", help="only rebuild the report")
    a = p.parse_args()
    engine = Engine(db_path=Path(tempfile.mkdtemp()) / "eval.db")
    if not a.report:
        llm, done = LLMClient(max_retries=6, max_wait=60), saved()
        assistant = Assistant(engine, llm, a.prompt)
        todo = [c for c in load_cases() if (not a.only or a.only in c["id"])
                and fingerprint(c, llm.model, a.prompt) not in done]

        def run(c: dict) -> str:
            try:
                r = assistant.ask(c["messages"], NOW)
            except LLMError as e:
                return f"none {c['id']}: {e}"
            rec = dict(key=fingerprint(c, llm.model, a.prompt), case=c["id"], model=llm.model, prompt=a.prompt,
                       ran_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), reply=r.text, source=r.source,
                       unsupported_figures=r.unsupported_figures, tool_calls=r.tool_calls, request=r.request,
                       quote=r.quote and dict(recommended=r.quote["recommended"], routes=[
                           {k: x[k] for k in ("rails", "received", "cost_usd", "risk")} for x in r.quote["routes"]]),
                       usage=r.usage)
            with write_lock, RUNS.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            s = score(c, rec, engine)
            return f"{'ok  ' if all(s.values()) else 'FAIL'} {c['id']:<24} {[k for k, v in s.items() if not v] or ''}"

        write_lock = threading.Lock()
        with ThreadPoolExecutor(a.jobs) as pool:
            for line in pool.map(run, todo):
                print(line, flush=True)
        left = sum(fingerprint(c, llm.model, a.prompt) not in saved() for c in todo)
        if left:
            print(f"{left} cases got no answer from the model. Run the same command again to continue.")
    text = report(engine)
    REPORT.write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
