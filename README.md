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
Next: LightGBM quantile ETAs with conformal calibration, Monte Carlo deadline routing,
bandit, FastAPI, map front end.

## Simulated year (seed 0)
`remitroute-sim --days 365 --per-day 400` (about 3 minutes) writes `data/sim/transfers.parquet`
and `data/sim/hops.parquet`: 145,964 transfers, 690,880 hop logs, 570 hidden outages.
The static planner's promise is late by more than an hour on 24% of delivered transfers,
and hops during an outage succeed 40% of the time vs 99.6% normally. Those gaps are what
the ML models and the bandit have to close. Columns named `hidden_*` hold the simulator's
secret state and are for analysis only, never features.
See [docs/design.md](docs/design.md).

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
