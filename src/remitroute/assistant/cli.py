"""`remitroute-ask "send $2000 from the US to Japan by tomorrow night"`, or no argument for a conversation."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Ask RemitRoute in plain language")
    p.add_argument("question", nargs="*", help="leave out to have a conversation")
    p.add_argument("--verbose", action="store_true", help="also print the tool calls and the checks")
    a = p.parse_args(argv)

    from . import Assistant, LLMClient, LLMError
    try:
        llm = LLMClient()
    except LLMError as e:
        sys.exit(str(e))
    from ..service import Engine
    db = Path(os.environ.get("REMITROUTE_DB") or Path(tempfile.mkdtemp()) / "ask.db")
    assistant, history = Assistant(Engine(db_path=db), llm), []
    question = " ".join(a.question)
    while True:
        if not question:
            try:
                question = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if not question:
                continue
        history.append(dict(role="user", content=question))
        try:
            r = assistant.ask(history)
        except LLMError as e:
            sys.exit(str(e))
        if a.verbose:
            for c in r.tool_calls:
                print(f"[{c['name']} {c['arguments']}{'' if c['ok'] else ' -> error'}]", file=sys.stderr)
            print(f"[answer from: {r.source}; tokens: {r.usage}]", file=sys.stderr)
        print(r.text)
        if a.question:
            return
        history.append(dict(role="assistant", content=r.text))
        question = ""


if __name__ == "__main__":
    main()
