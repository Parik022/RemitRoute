# RemitRoute

Route-agnostic cross-border payment routing. Give it a sender country, a receiver country
(or the same one), an amount and a time; it returns every route that is best on cost vs
arrival time, with hop-by-hop tracking: rails, cut-off waits, fees and FX at each hop.

```
$ remitroute --from US --to JP --amount 2000 --at 2026-12-21T15:00
FASTEST   FedNow pay-in -> MTO-Beta book transfer -> Zengin payout       3 min,  $28.89
CHEAPEST  ACH pay-in -> MTO-Alpha book transfer -> Zengin payout        4.5 h,   $11.39
```

Status: week 1. Done: graph, calendars, exact Pareto router (1.7 ms p50 per query),
compliance filters, real daily FX history, and a transfer simulator with hidden dynamics.
Week 2: LightGBM hop P50/P90 and failure models with conformal calibration, and Monte Carlo
chance-constrained deadline routing. Next: sliding-window bandit and failover, FastAPI,
full five-policy evaluation, map front end.

## Simulated year (seed 0)
`remitroute-sim --days 365 --per-day 400` (about 3 minutes) writes `data/sim/transfers.parquet`
and `data/sim/hops.parquet`: 145,964 transfers, 690,433 hop logs, 570 hidden outages.
The static planner's promise is late by more than an hour on 26% of delivered transfers,
and hops during an outage succeed 41% of the time vs 99.5% normally. Those gaps are what
the ML models and the bandit have to close. Columns named `hidden_*` hold the simulator's
secret state and are for analysis only, never features.
See [docs/design.md](docs/design.md).

## Hop delivery-time models (week 2)
`python -m remitroute.ml.train_eta` (about 25 s) trains on 8 months of hops, calibrates on
2, tests on the last 2. Full numbers: [reports/eta_report.md](reports/eta_report.md).

| P90 promise | overall coverage | lanes off target by >5 pts | coverage during outages |
|---|---|---|---|
| static SLA priors | 87.6% | 40% of 94 lanes | 44.6% |
| LightGBM + conformal | 90.1% | 2% | 64.2% |

The failure classifier lifts AUC from 0.61 (static priors) to 0.77, mostly from live
operator-health features (failure rate and slowness over the last hour, from finished
hops only).

## Deadline routing (Monte Carlo, chance-constrained)
"Cheapest route that arrives by the deadline with 90% probability." Per-hop P90s don't add
up and cut-offs make delays jump, so the router samples whole paths over the learned hop
distributions (`src/remitroute/risk.py`, about 0.05 s per query).

```
$ remitroute --from US --to JP --amount 2000 --kyc 2 --deadline 6 --at 2026-12-21T15:00
   $21.95  on time 43.4%  P90 1d 6h 55m  plan says 5h 00m  SWIFT > Zengin core hours
   $22.85  on time 64.2%  P90 1d 4h 20m  plan says 4h 01m  SWIFT > Zengin (24x7)
-> $29.68  on time 90.6%  P90     5h 33m  plan says    31m  FedNow pay-in > MTO-Alpha > Zengin payout
   $47.62  on time 96.4%  P90     1h 46m  plan says    20m  USDC on-ramp > USDC off-ramp
```

Held-out evaluation (`python -m remitroute.ml.eval_deadline --n 3000`, 2,888 requests from
the last two months, each route executed in the simulator with common random numbers;
[reports/deadline_eval.md](reports/deadline_eval.md)):

| policy | on time | failed | mean cost |
|---|---|---|---|
| cheapest meeting the deadline on static priors | 74.9% | 3.2% | $14.28 |
| same with learned P50 delays | 75.9% | 3.2% | $14.57 |
| **Monte Carlo, 90% chance constraint** | **84.2%** | 3.4% | $16.45 |
| always fastest | 84.0% | 4.8% | $19.19 |

The chance-constrained router is as punctual as always paying for the fastest route, at
14% lower cost, and 9 points more punctual than deadline routing on averages. Some 1-hour
deadlines are infeasible for every policy, which is why no policy reaches 90% overall.

## Web demo
`web/` is a static page over precomputed engine output (all 240 corridors x 3 amounts x 2
departure times; `python scripts/build_web_data.py` rebuilds `web/data/`). Serve it with
`python -m http.server -d web` and open http://localhost:8000. It shows the Pareto routes on
a world map, Monte Carlo on-time curves against a deadline slider, and a hop-by-hop live
tracker. A FastAPI backend for live queries comes next.

## Run
```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest -q
remitroute --from KE --to PH --amount 50000 --all
remitroute-sim                          # one simulated year -> data/sim (3 min)
python -m remitroute.ml.train_eta       # models -> models/, report -> reports/
remitroute --from US --to JP --amount 2000 --deadline 6
```

Data note: real inputs are corridor fees and FX margins from the World Bank Remittance
Prices Worldwide data (last four quarters to 2025 Q3; 34 of our corridors priced directly,
the rest from the sending country's quotes; see `scripts/build_rpw_calibration.py`), public
holidays, rail hours and cut-offs, and daily FX from the US Federal Reserve H.10 release (AUD BRL CAD EUR GBP INR JPY MXN SGD ZAR) plus the AED peg.
NGN, KES and PHP rates, hop delays, failures and outages are simulated. MTO names are
fictional.
