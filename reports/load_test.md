# API load test

`loadtest/bench.py`: closed-loop clients sending `POST /v1/quotes` (10 busy corridors, mixed
amounts, deadlines of none / 3 h / 24 h, no explanations) for 20 s against uvicorn on a
4-vCPU cloud container. Each quote runs the Pareto search three times (static, learned
P50, learned P90 delays), LightGBM inference on every candidate hop, and 400 Monte Carlo
paths per candidate route.

| workers | clients | requests/s | p50 | p95 | p99 | errors |
|---|---|---|---|---|---|---|
| 4 | 1 | 22.3 | 43 ms | 56 ms | 64 ms | 0 |
| 4 | 8 | 51.9 | 161 ms | 218 ms | 244 ms | 0 |
| 4 | 32 | 74.4 | 404 ms | 680 ms | 827 ms | 0 |
| 1 | 4 | 12.9 | 311 ms | 359 ms | 372 ms | 0 |

The work is CPU-bound (Monte Carlo through business-hour schedules is a Python loop), so
throughput scales with processes, not threads. Transfers and operator events have since moved
to SQLite, shared by all workers on one machine; re-measured against the in-memory version on
the same container, quotes were no slower (184 vs 217 ms p50 at 8 clients).
The bare Pareto search alone is
1.7 ms p50 (see README).

Reproduce:

    uvicorn remitroute.service:app --app-dir src --port 8000 --workers 4
    python loadtest/bench.py --clients 8 --seconds 20
