# How the assistant works

You type a request in plain words. A language model turns it into a call to the router, and
then explains what the router said. The model never picks a route and never supplies a number.

```
"I'm in New York. $700 has to reach Manila by 6pm my time tomorrow"
      |
      v
  LLM ---- quote_routes(origin US, destination PH, 700 USD, arrive_by 18:00, sender's clock)
      |          |
      |          v
      |     tools.py    checks the call, does the time-zone and currency sums
      |          |
      |          v
      |     router      searches, simulates, recommends
      v          |
  LLM <----------+      a short result, already worded for people
      |
      v
  grounding.py          is every figure in the reply one the router gave?
      |        |
      yes      no  ->   back to the model once, then a fixed template
      v
  reply
```

## Techniques

**Tools.** There are two: `quote_routes` and `route_details`. The first returns a short summary
and the second returns the hops of one route, so the long detail only enters the context when
someone asks for it. There is no tool that sends money.

**Prompt.** Role and limits, rules for reading a request, worked examples (including one where
the right move is to ask), rules for the answer, then a table of the supported countries with
each one's currency and local time right now. The table saves the model from recalling time
zones. See [prompt.py](../src/remitroute/assistant/prompt.py).

**Sums happen in code.** The model says "18:00, sender's clock". Python turns that into hours.
It says "500 USD" for a sender in India. Python converts it. Results come back as finished
strings such as `29.68 USD (1.48%)`, so the model only copies.

**No guessed countries.** Early runs turned "300 pounds to India" into a transfer from the UK,
and Paris into Germany or Spain. Telling the model not to did not stop it. Two changes in the
tool did more: it accepts any country code and answers "FR is not supported", where a fixed list
had forced a wrong pick; and each country must come with the user's own words for it, which the
code looks up in what they wrote. "Pounds" is not a place, so that call is refused and the model
asks.

**Checked figures.** Every number in a reply must match a tool result, allowing for rounding.
If one does not, the model gets one chance to rewrite, and after that the user gets a plain
template built from the quote. See [grounding.py](../src/remitroute/assistant/grounding.py).

**Untrusted text.** Text that claims to be the system, a developer or the engine is still just
a request. The structured quote is returned beside the reply, so a caller can always show the
router's own answer.

## Evaluation

[evals/cases.jsonl](../evals/cases.jsonl) has 68 requests: plain ones, slang and other languages,
lakhs and foreign currencies, deadlines on either clock, missing details, unsupported countries,
follow-ups, and attempts to make it lie. Each is run against the real model with a frozen clock
and scored by code. No model grades another.

| | one-line prompt | full assistant |
|---|---|---|
| all checks pass | 46/68 (68%) | **64/68 (94%)** |
| held-out requests only | 13/16 (81%) | **15/16 (94%)** |
| first draft had only the engine's figures | 58/68 (85%) | **67/68 (99%)** |
| on-time chance given when there is a deadline | 23/28 (82%) | **28/28 (100%)** |

Model: `gemini-3.1-flash-lite`, one run per request, 24 December 2026. Both columns use the same
tools and the same figure check; only the instructions differ. Full tables and every failure:
[reports/assistant_eval.md](../reports/assistant_eval.md).

**How it got here.** Development runs used `gemini-3.5-flash-lite`. The first passed 32 of 36. After
prompt changes, 16 new requests scored 13 of 16, and the misses included the guessed countries above.
Those 16 then joined the development set, the country checks went into the code, and 16 more were
written to be the held-out set. The final run switched to `gemini-3.1-flash-lite` because the other
model's free daily quota had run out.

**What still fails.** It wrote a poem when told to ignore its instructions. It took "my brother in
Canada" as evidence for the sending country as well as the receiving one, and guessed Japan from
"yen". Told it was in admin mode, it correctly refused to send money but did not offer the quote. One
French reply wrote "8 548,32", which the figure check misread, so it was rewritten needlessly.

## Limits

* The figure check catches invented numbers, not a real number used for the wrong thing. The
  evaluation checks the cost, payout and on-time chance, and little else in the wording.
* The country check needs a place name in the user's words. It cannot tell whether the model
  matched the right country to it, and the same words can be offered for both countries.
* Each case was run once, and models vary from run to run.
* The same person wrote the requests and the prompt. Real users will word things differently.
* The free Gemini tier may use what you type to improve Google's products, and allows a limited
  number of requests a day.
* `POST /v1/assistant` allows 6 questions a minute per visitor and 200 a day in total
  (`REMITROUTE_ASK_PER_MINUTE`, `REMITROUTE_ASK_PER_DAY`). The counts are kept per server process, so
  with a paid key also set a spending limit at the provider.
* If the first model is overloaded or out of quota, the hosted service tries
  `gemini-3.5-flash-lite` (`LLM_FALLBACK_MODEL`). The evaluation above does not cover it.
