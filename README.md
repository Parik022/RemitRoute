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
Week 2 started: LightGBM hop P50/P90 and failure models with conformal calibration.
Next: Monte Carlo deadline routing on the learned delays, bandit, FastAPI, map front end.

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

## Run
```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest -q
remitroute --from KE --to PH --amount 50000 --all
```

Data note: real inputs are corridor fees and FX margins from the World Bank Remittance
Prices Worldwide data (last four quarters to 2025 Q3; 34 of our corridors priced directly,
the rest from the sending country's quotes; see `scripts/build_rpw_calibration.py`), public
holidays, rail hours and cut-offs, and daily FX from the US Federal Reserve H.10 release (AUD BRL CAD EUR GBP INR JPY MXN SGD ZAR) plus the AED peg.
NGN, KES and PHP rates, hop delays, failures and outages are simulated. MTO names are
fictional.
