# RemitRoute

Route-agnostic cross-border payment routing. Give it a sender country, a receiver country
(or the same one), an amount and a time; it returns every route that is best on cost vs
arrival time, with hop-by-hop tracking: rails, cut-off waits, fees and FX at each hop.

```
$ remitroute --from US --to JP --amount 2000 --at 2026-12-21T15:00
FASTEST   FedNow pay-in -> MTO-Beta book transfer -> Zengin payout       3 min,  $28.89
CHEAPEST  ACH pay-in -> MTO-Alpha book transfer -> Zengin payout        4.5 h,   $11.39
```

Status: week 1 (graph, calendars, exact Pareto router, compliance filters, tests).
Next: transfer simulator with hidden outages, LightGBM quantile ETAs with conformal
calibration, Monte Carlo deadline routing, bandit, FastAPI, map front end.
See [docs/design.md](docs/design.md).

## Run
```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest -q
remitroute --from KE --to PH --amount 50000 --all
```

Data note: holidays, rail hours and cut-offs are real; hop delays and failures are
simulated. MTO names are fictional.
