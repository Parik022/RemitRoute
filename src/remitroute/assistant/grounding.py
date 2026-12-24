"""Check that every figure in a reply came from the router, not from the model.

A figure passes if it equals a source figure, or that figure rounded to the decimals the
reply shows ("$30" for 29.68). "3.659,09" and "9,24" are read the way a Spanish or German
reply means them. This catches invented and miscalculated numbers. It does not catch a real
number used for the wrong thing; the evaluation looks for that separately.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.M)
_SPACE_IN_NUMBER = re.compile(r"(?<=\d)[\u00a0\u202f](?=\d{3}(?!\d))")  # French thousands separators
_POINT_DECIMAL = re.compile(r"\d+(,\d{2,3})*(\.\d+)?")  # 1,234.56 and 1,50,000
_COMMA_DECIMAL = re.compile(r"\d{1,3}(\.\d{3})+(,\d+)?|\d+,\d{1,2}")  # 1.234,56 and 9,24


def numbers(text: str) -> list[str]:
    return _NUMBER.findall(_SPACE_IN_NUMBER.sub("", _LIST_MARKER.sub("", text)))


def readings(n: str) -> list[Decimal]:
    """What a written figure can mean: 1.234 is a decimal in English and a thousand in German."""
    out = []
    if _POINT_DECIMAL.fullmatch(n):
        out.append(Decimal(n.replace(",", "")))
    if _COMMA_DECIMAL.fullmatch(n):
        out.append(Decimal(n.replace(".", "").replace(",", ".")))
    return out


def supported(x: Decimal, known: set[Decimal]) -> bool:
    step = Decimal(1).scaleb(x.as_tuple().exponent)
    return any(x == k or x in (k.quantize(step, ROUND_HALF_UP), k.quantize(step, ROUND_HALF_EVEN)) for k in known)


def ungrounded(reply: str, sources: list[str]) -> list[str]:
    """Figures in the reply that no source supports, in order of appearance."""
    known = {x for s in sources for n in _NUMBER.findall(s) for x in readings(n)[:1]}
    bad = [n for n in numbers(reply) if not any(supported(x, known) for x in readings(n))]
    return list(dict.fromkeys(bad))
