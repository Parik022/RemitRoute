# RemitRoute

**[Live demo](https://remitroute-gamma.vercel.app/)**

**The cheapest cross-border route that still arrives on time, with hop-by-hop tracking.**

Give it a sender country, a receiver country (or the same one), an amount, a time and,
if you like, a deadline. It searches a graph of banks, payment rails, money-transfer
operators and a stablecoin ramp, learns how long each hop really takes and how often it
fails, and picks the cheapest route that arrives by the deadline with 90% probability.
When a hop fails mid-transfer it re-routes from wherever the money is. Any country pair
works; US to Japan is just the demo story.

```
$ remitroute --from US --to JP --amount 2000 --kyc 2 --deadline 6 --at 2026-12-21T15:00
   $21.95  on time 43.4%  P90 1d 6h 55m  plan says 5h 00m  SWIFT > Zengin core hours
   $22.85  on time 64.2%  P90 1d 4h 20m  plan says 4h 01m  SWIFT > Zengin (24x7)
-> $29.68  on time 90.6%  P90     5h 33m  plan says    31m  FedNow pay-in > MTO-Alpha > Zengin payout
   $47.62  on time 96.4%  P90     1h 46m  plan says    20m  USDC on-ramp > USDC off-ramp
```

## Results

Held-out evaluation on 2,877 deadline requests from the last two simulated months. Every
policy picks from the same candidates, and each pick is executed in the simulated world
with the same random seed. Intervals are 95% paired bootstrap
([reports/policy_eval.md](reports/policy_eval.md)).

| policy | on time | failed | mean cost |
|---|---|---|---|
| cheapest meeting the deadline on advertised SLAs | 74.8% | 3.7% | $13.68 |
| same, with learned typical (P50) delays | 76.6% | 3.7% | $13.98 |
| always the fastest route | 84.5% | 4.9% | $18.57 |
| always the fastest route, with our failover | 87.2% | 0.4% | $18.57 |
| Monte Carlo, 90% chance constraint (LightGBM + CQR) | 84.5% | 3.9% | $15.85 |
| **RemitRoute** (+ operator-health bandit + failover) | **86.3%** | **0.4%** | **$15.82** |
| oracle (knows every outcome in advance) | 86.9% | 2.0% | $14.47 |

* **Same punctuality class, 15% cheaper.** Always buying the fastest route costs $18.57 on
  average; RemitRoute costs $15.82. Give the fastest-route baseline the same re-routing and it
  is 0.9 points more punctual (87.2%), for 17% more money.
* **Failures drop from 113 to 11 in 2,877 transfers** (3.9% to 0.4%), and that comes from
  failover, not from route choice: any policy with it fails about 0.4%. The first version only
  re-routed from where the money was, which left 2.6% failing, because money inside an
  operator's pool can only leave through that operator. Pulling it back to the sender's bank
  and retrying fixed most of the rest.
* A refund is **assumed** to take 1 hour. If it took 24 hours, on-time falls to 85.5% and
  failures stay near 0.3%.
* The bandit and the live-health features each move on-time by 0.3 points or less, within
  noise. The conformal step matters for calibrated promises, not for this metric.
* It is **11.5 points more punctual** than deadline routing on advertised times. The oracle has
  no failover, so it is a bound on route choice only.
* Some 1-hour deadlines are infeasible for every policy (even the oracle reaches only 74%
  at 1 hour), which is why nothing gets to 90% overall.

Hop models ([reports/eta_report.md](reports/eta_report.md), [reports/shap_report.md](reports/shap_report.md)):

| P90 promise | coverage | lanes off target by >5 pts | coverage during outages |
|---|---|---|---|
| advertised SLAs | 87.6% | 40% of 94 lanes | 44.6% |
| LightGBM + conformal (CQR) | 90.1% | 2% | 64.2% |

Failure AUC goes from 0.61 (advertised success rates) to 0.77. SHAP shows why: live
operator-health features explain 35% of the failure model's output on normal hops and 80%
during outages.

Service ([reports/load_test.md](reports/load_test.md)): a full quote (three Pareto searches,
LightGBM on every candidate hop, 400 Monte Carlo paths per route, SHAP reasons) takes
43 ms p50; 52 quotes/s at 218 ms p95 on 4 vCPUs. The bare Pareto search is 1.7 ms p50.

## How it works

```
                 World Bank RPW fees, Fed H.10 FX, holidays and cut-offs
                                    |
  graph.py   109 accounts, 964 hops: SWIFT + correspondents, domestic instant/batch rails,
             3 MTO networks, USDC ramp. Each hop: fees, FX margin, schedule, limits, KYC
                                    |
  router.py  exact multi-criteria label-setting search (Martins) -> every route that is
             best on (arrival, amount delivered); exact because hops are FIFO and monotone
                                    |
  ml/        LightGBM P50 / P90 delay + failure per hop, live operator-health features,
             conformal calibration (CQR, per rail kind); SHAP reasons
                                    |
  risk.py    sample whole paths through schedules, delays and failures (Monte Carlo);
             pick the cheapest with P(on time) >= 90%
  bandit.py  sliding-window Beta posterior per operator, Thompson draws inside the Monte Carlo
                                    |
  failover.py  execute hop by hop; on failure re-route from where the money is
  service.py   FastAPI: quotes, transfers, live hop events (SSE), metrics
```

The data a real router would learn from (hop-level timings and failures) is not public,
so `simulator.py` generates a year of it with hidden dynamics the router never sees:
outages, drifting success rates, per-lane delay bias, cut-off congestion, weekend and
overnight slowdowns, compliance holds. Seed 0: 145,964 transfers, 690,433 hops, 570
outages; the advertised plan is late by more than an hour on 26% of transfers. Details:
[docs/design.md](docs/design.md).

## API

```
uvicorn remitroute.service:app --app-dir src --port 8000      # or: docker build -t remitroute . && docker run -p 8000:8000 remitroute

curl -X POST localhost:8000/v1/quotes -H 'content-type: application/json' \
  -d '{"origin":"US","destination":"JP","amount":2000,"deadline_hours":24}'
curl -X POST localhost:8000/v1/transfers -H 'content-type: application/json' \
  -d '{"origin":"US","destination":"JP","amount":2000,"deadline_hours":24}'
curl -N localhost:8000/v1/transfers/<id>/events      # hop_started / hop_finished / done
```

| endpoint | what it does |
|---|---|
| `POST /v1/quotes` | Pareto routes, each with P(success), P(on time), P50/P90 arrival; the recommended route; top SHAP reasons per hop |
| `POST /v1/transfers` | send on the recommended (or a chosen) route; runs in the simulated world with failover |
| `GET /v1/transfers/{id}` | where the money is now: finished, in-progress and failed hops |
| `GET /v1/transfers/{id}/events` | the same as a Server-Sent Events stream |
| `GET /v1/transfers/{id}/ledger` | its double-entry postings, in integer minor units |
| `GET /v1/ledger/check` | reconciles every transfer: journals balance, no money stranded |
| `GET /v1/operators` | the bandit's live failure-rate posterior per operator |
| `GET /healthz`, `GET /metrics` | liveness, counters, quote latency p50/p99 |

### Money safety

* **Retries cannot double-send.** `POST /v1/transfers` takes an `Idempotency-Key`; 16 concurrent
  retries of one request create one transfer. A reused key with a different body gets a 409.
* **Every movement is double-entry**, in integer minor units, in an append-only table. Currency
  conversion goes through an FX book, and a refund is the exact negation of what it undoes. A
  property test sends 500 random transfers through broken operators and checks that every
  journal balances and the money is in exactly one place.
* **A crash loses nothing.** Transfer, events and postings commit in one SQLite transaction. After
  `kill -9` a restarted server, with any number of workers, continues from the same hop.

Transfers replay on an accelerated clock (`REMITROUTE_SPEED`, default 3,600 simulated
seconds per real second). Interactive docs at `/docs`.

## Web demo

`web/` is a static page over precomputed engine output (240 corridors x 6 amounts x 2
departure times; `python scripts/build_web_data.py` rebuilds it). Type any amount: the page
reprices every fee and FX step exactly and drops routes whose limits the amount breaks. `python -m http.server -d web`
and open http://localhost:8000: spin the globe, follow a transfer hop by hop, race the routes
against your deadline, and break a partner mid-flight to see
the engine's re-route, and switch partners off to see the pick change.

## Put it online

- Page only: point any static host at the `web/` folder (Vercel: Root Directory `web`, no build step).
- Page and API: `render.yaml` runs the Docker image on Render. The page is at `/`, the API docs at `/docs`.
  A free instance sleeps when idle and loses its transfer database on restart.

## Run everything

```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,api]'
pytest -q                                          # 195 tests
remitroute --from KE --to PH --amount 50000 --all
remitroute-sim                                     # simulated year -> data/sim (3 min)
python -m remitroute.ml.train_eta                  # models -> models/ (committed), reports/
python -m remitroute.ml.explain                    # SHAP report
python -m remitroute.ml.eval_policies --n 3000 --jobs 4   # final evaluation
remitroute-api                                     # the HTTP service
python loadtest/bench.py --clients 8               # or: locust -f loadtest/locustfile.py
```

CI (`.github/workflows/ci.yml`) runs the tests, builds the Docker image and smoke-tests it.

## Where things are

| path | contents |
|---|---|
| `src/remitroute/world.py`, `graph.py`, `schedule.py` | countries, rails, operators; the graph; business calendars |
| `src/remitroute/router.py` | Pareto route search and route picking |
| `src/remitroute/simulator.py` | the simulated world and the logging policy |
| `src/remitroute/ml/` | features, training, predictor, SHAP, evaluations |
| `src/remitroute/risk.py`, `bandit.py`, `failover.py` | Monte Carlo routing, operator health, re-routing |
| `src/remitroute/payments.py` | ledger, idempotency, durable transfers |
| `src/remitroute/service.py` | FastAPI service |
| `reports/` | every number quoted above |
| `docs/design.md`, `docs/writeup.md` | design notes; the case-study write-up |

## Data and limits

Real inputs: corridor fees and FX margins from the World Bank Remittance Prices Worldwide
data (last four quarters to 2025 Q3; 34 corridors priced directly, the rest from the sending
country's quotes), public holidays, rail hours and cut-offs, and daily FX from the Federal
Reserve H.10 release (AUD BRL CAD EUR GBP INR JPY MXN SGD ZAR) plus the AED peg. Simulated:
NGN, KES and PHP rates, hop delays, failures and outages. MTO names are fictional. Results
are on simulated hop data, so they show the method works and how much each part
contributes, not what a specific real provider would see.
