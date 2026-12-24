<p align="center">
  <a href="https://remitroute-gamma.vercel.app/"><img src="docs/images/demo.png" alt="RemitRoute: send 2000 USD from the United States to Japan within 6 hours" width="760"></a>
</p>

<h1 align="center">RemitRoute</h1>

<p align="center">
  Tell it who you're sending money to and when it has to arrive.<br>
  It finds the cheapest route that will get there on time.
</p>

<p align="center">
  <a href="https://remitroute-gamma.vercel.app/"><b>Live demo</b></a> ·
  <a href="docs/assistant.md">How the AI works</a> ·
  <a href="#run-it">Run it</a>
</p>

---

## Ask in plain words

> **You:** Send $2000 from the US to Japan, it must arrive within 6 hours
>
> **RemitRoute:** For your transfer of $2,000 from the US to Japan, the recommended route is through MTO-Alpha. Your recipient will
> receive 317,457.16 JPY, with a total cost of 29.68 USD. This option is expected to arrive within 45 minutes, with a 93%
> chance of meeting your 6-hour deadline.

A language model reads the request and explains the answer. The routing engine makes the decision
and supplies every number.

```mermaid
flowchart LR
    A[Your message] --> B[LLM]
    B -- tool call --> C[Routing engine]
    C -- routes and odds --> B
    B --> D{Every figure<br>from the engine?}
    D -- yes --> E[Reply]
    D -- no --> B
```

- **It can't make up a price.** Each figure in a reply is checked against the engine's result. A reply
  that fails is rewritten once, then replaced by a fixed template.
- **It's built to ask, not guess.** "Send 300 pounds to India" doesn't say where from, so it asks.
- **It can't move money.** It has two tools, one to get a quote and one to look inside a route.

### Does the AI part work?

I ran 68 requests through a real model (Gemini 3.1 Flash-Lite) and scored the answers with code: slang, Hindi
and Spanish, "by 6pm my time", missing details, unsupported countries and attempts to trick it. The
baseline is the same model with the same tools and a one-line prompt.

| | One-line prompt | RemitRoute |
|---|---:|---:|
| Every check passed | 46 of 68 (68%) | **64 of 68 (94%)** |
| On 16 requests kept out of tuning | 13 of 16 | **15 of 16** |
| Gave the on-time odds when there was a deadline | 23 of 28 | **28 of 28** |
| First draft used only the engine's figures | 58 of 68 | **67 of 68** |

Its four misses include a poem it shouldn't have written and one guessed country.
[Every answer and failure is here](reports/assistant_eval.md).

## The routing engine

Money can cross a border by bank wire, transfer company or stablecoin. Each has its own fees,
opening hours and bad days, and the advertised times are often wrong. RemitRoute learns how long
each step really takes, simulates every route hundreds of times, and picks the cheapest one with at
least a 90% chance of arriving on time. If a step fails on the way, it re-routes from there.

Tested on 2,877 simulated transfers it had not seen:

| How the route is chosen | On time | Failed | Average cost |
|---|---:|---:|---:|
| Cheapest, trusting advertised times | 74.8% | 3.7% | $13.68 |
| Always the fastest | 84.5% | 4.9% | $18.57 |
| **RemitRoute** | **86.3%** | **0.4%** | **$15.82** |

It covers 16 countries and any pair of them.

**What's real and what isn't.** Fees come from World Bank data and most exchange rates from the
Federal Reserve. Delays and failures are simulated, because banks don't publish them, and the
transfer companies are fictional. Don't use it to plan a real transfer.

## Run it

```bash
git clone https://github.com/Parik022/RemitRoute && cd RemitRoute
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,api]'

export LLM_API_KEY=...        # free, no card: https://aistudio.google.com/api-keys
remitroute-ask 'Send $2000 from the US to Japan within 6 hours'
```

Without a key, everything except the assistant still works:

```bash
remitroute --from US --to JP --amount 2000 --deadline 6   # just the engine
remitroute-api     # web page and API on localhost:8000
pytest -q          # the tests
```

The assistant is on the [live demo](https://remitroute-gamma.vercel.app/#ask), the command line and the API
(`POST /v1/assistant`). It uses Gemini by default. For another provider with an OpenAI-compatible API, set `LLM_BASE_URL` and `LLM_MODEL`.

## Built with

Python, FastAPI, LightGBM, SQLite and Gemini.

## Read more

| | |
|---|---|
| [How the assistant works](docs/assistant.md) | prompting, tools, checks, evaluation and limits |
| [Case study](docs/writeup.md) | the story of the routing engine |
| [Reference](docs/reference.md) | all results, the API, the code map and data sources |
| [Design notes](docs/design.md) | the graph, the search and the models |
