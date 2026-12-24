"""Minimal client for any OpenAI-compatible chat endpoint. Defaults to Gemini's free tier.

    LLM_API_KEY    (or GEMINI_API_KEY)  the key, from the environment only
    LLM_BASE_URL   default https://generativelanguage.googleapis.com/v1beta/openai
    LLM_MODEL      default gemini-3.1-flash-lite
"""
from __future__ import annotations

import os
import time

import httpx

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL = "gemini-3.1-flash-lite"
RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """The model could not be reached, or sent something unusable."""


class LLMNotConfigured(LLMError):
    """No API key in the environment."""


class LLMClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None,
                 timeout: float = 45, max_retries: int = 2, max_wait: float = 8,
                 transport: httpx.BaseTransport | None = None):
        key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMNotConfigured("set LLM_API_KEY (or GEMINI_API_KEY) to use the assistant")
        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL
        self.max_retries, self.max_wait = max_retries, max_wait
        self._http = httpx.Client(
            base_url=(base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/") + "/",
            headers={"Authorization": f"Bearer {key}"}, timeout=timeout, transport=transport)

    def chat(self, messages: list[dict], tools: list[dict]) -> tuple[dict, dict]:
        """One completion: (assistant message exactly as received, token usage).

        The message is returned untouched because Gemini attaches a signature to its tool calls
        and rejects the next request if it does not come back.
        """
        body = dict(model=self.model, messages=messages, tools=tools, tool_choice="auto")
        for attempt in range(self.max_retries + 1):
            wait = min(self.max_wait, 2.0 ** attempt)
            try:
                r = self._http.post("chat/completions", json=body)
            except httpx.TransportError as e:
                error = f"cannot reach the model: {type(e).__name__}"
            else:
                if r.status_code == 200:
                    try:
                        data = r.json()
                        return data["choices"][0]["message"], data.get("usage") or {}
                    except (ValueError, KeyError, IndexError, TypeError):
                        raise LLMError("the model sent a malformed response") from None
                error = f"the model API answered {r.status_code}: {r.text[:300]}"
                if r.status_code not in RETRY_STATUS or "PerDay" in r.text:  # a daily quota will not come back in time
                    raise LLMError(error)
                try:
                    wait = min(self.max_wait, float(r.headers["retry-after"]))
                except (KeyError, ValueError):
                    pass
            if attempt < self.max_retries:
                time.sleep(wait)
        raise LLMError(error)
