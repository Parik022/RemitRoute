"""The assistant's loop: model -> tool calls -> model -> checked reply."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .grounding import ungrounded
from .prompt import system_prompt
from .tools import TOOLS, ToolBox

MAX_TURNS = 6  # model calls per reply, including one correction


@dataclass
class Reply:
    text: str
    quote: dict | None = None  # the engine's own answer, untouched by the model
    request: dict | None = None  # what the engine was asked
    tool_calls: list[dict] = field(default_factory=list)
    unsupported_figures: list[str] = field(default_factory=list)  # in the model's first draft
    source: str = "model"  # model | corrected | template
    usage: dict = field(default_factory=lambda: dict(model_calls=0, input_tokens=0, output_tokens=0))


class Assistant:
    def __init__(self, engine, llm, prompt_style: str = "full"):
        self.engine, self.llm, self.prompt_style = engine, llm, prompt_style

    def ask(self, conversation: list[dict], now: datetime | None = None) -> Reply:
        """`conversation` is [{"role": "user" | "assistant", "content": str}, ...], ending with the user."""
        now = now or datetime.now(timezone.utc)
        box = ToolBox(self.engine, now, "\n".join(m["content"] for m in conversation if m["role"] == "user"))
        messages: list[dict] = [dict(role="system", content=system_prompt(now, self.prompt_style)), *conversation]
        said = [m["content"] for m in conversation]
        results: list[str] = []
        out = Reply("")
        for _ in range(MAX_TURNS):
            msg, usage = self.llm.chat(messages, TOOLS)
            out.usage["model_calls"] += 1
            out.usage["input_tokens"] += usage.get("prompt_tokens") or 0
            out.usage["output_tokens"] += usage.get("completion_tokens") or 0
            messages.append(msg)
            if msg.get("tool_calls"):
                for call in msg["tool_calls"]:
                    f = call["function"]
                    result, ok = box.run(f["name"], f["arguments"])
                    results.append(json.dumps(result, ensure_ascii=False))
                    out.tool_calls.append(dict(name=f["name"], arguments=f["arguments"], ok=ok))
                    messages.append(dict(role="tool", tool_call_id=call["id"], content=results[-1]))
                continue
            text = (msg.get("content") or "").strip()
            # with a quote in hand only the engine's figures count; otherwise the reply may repeat the conversation's
            bad = ungrounded(text, results if box.quote else results + said + [messages[0]["content"]])
            if text and not bad:
                out.text = text
                break
            if out.source == "corrected":  # it has had its second chance
                break
            out.source, out.unsupported_figures = "corrected", bad
            messages.append(dict(role="user", content=(
                "[Automatic check, not from the user] "
                + (f"These figures are not in any tool result: {', '.join(bad)}. " if bad else "The answer was empty. ")
                + "Write the whole answer again using only figures copied from the tool results.")))
        if not out.text:
            out.text, out.source = template(box.summary), "template"
        out.quote, out.request = box.quote, box.args
        return out


def template(s: dict | None) -> str:
    """A plain answer with no model in it, for when the model's own could not be verified."""
    if s is None:
        return ("Sorry, I couldn't work that out. Please tell me the sending country, the receiving country, "
                "the amount and any deadline.")
    if not s["routes"]:
        return f"I couldn't find a route for {s['sending']} from {s['from_country']} to {s['to_country']}. {s['note']}"
    r = s["routes"][s["recommended_route"] - 1]
    parts = [f"The recommended route is {r['path']}. It costs {r['total_cost']} and they receive {r['they_receive']}."]
    if "typical_arrival" in r:
        parts.append(f"It typically arrives {r['typical_arrival']}.")
    if "chance_on_time" in r:
        parts.append(f"The chance of arriving on time is {r['chance_on_time']}.")
    if s.get("meets_reliability_target") is False:
        parts.append("No route is dependable enough for that deadline; this is the one most likely to make it.")
    return " ".join(parts)
