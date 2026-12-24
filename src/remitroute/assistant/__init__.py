"""Plain-language front end: an LLM turns a request into a router call and explains the result.

The LLM never chooses a route or produces a number. See core.py for the loop, tools.py for
what it may call, and grounding.py for the check on every figure in a reply.
"""
from .core import Assistant, Reply
from .llm import LLMClient, LLMError, LLMNotConfigured

__all__ = ["Assistant", "Reply", "LLMClient", "LLMError", "LLMNotConfigured"]
