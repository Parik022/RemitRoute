# Routing money like a delivery app routes riders

*A case study of RemitRoute, December 2026*

## The problem

A parent in the US sends $2,000 to a child in Japan. There are a dozen ways for that money
to move: a SWIFT wire through a correspondent bank, a money-transfer operator that takes
an ACH or FedNow pay-in and pays out over Japan's Zengin system, a stablecoin on-ramp and
off-ramp. They differ by 2 to 4x in cost and by hours to days in arrival time. The
advertised times are averages. Real hops miss cut-offs, wait for weekends and holidays,
and slow down or fail when a provider has a bad hour.

Ride-hailing and food delivery solved a version of this: estimate travel time with ML,
search the graph with those estimates, promise an ETA you can keep, and re-route when
something changes. RemitRoute applies the same recipe to cross-border payments, for any
country pair.

## What I built

1. **A payment graph.** 16 countries, 109 accounts, 964 hops. Each hop carries fees and an
   FX margin calibrated from the World Bank's Remittance Prices Worldwide data (26,245
   quotes), a business-hours schedule with real public holidays and cut-offs, amount
   limits and KYC requirements. Daily FX comes from the Federal Reserve's H.10 release.
2. **An exact multi-criteria router.** Cost and time pull in opposite directions, so the
   router returns every route that is not beaten on both. It is a Martins label-setting
   search, exact here because every hop is first-in-first-out in time and monotone in
   amount (waiting longer never gets you there sooner; sending more never delivers less).
   1.7 ms p50 per query.
3. **A simulated world to learn from.** Hop-level payment logs are not public, so I wrote a
   simulator with hidden dynamics the router never sees: provider outages, drifting
   success rates, per-lane delay bias, congestion near cut-offs, weekend and overnight
   slowdowns, compliance holds on large transfers. A simulated year has 146k transfers and
   690k hops, and the advertised plan is more than an hour late on 26% of them.
4. **Hop models.** LightGBM quantile models for typical (P50) and slow-case (P90) delay
   and a failure classifier, with features that are all available at decision time:
   calendar, amount, rail, and live operator health (failure rate and slowness over the
   last hour and day, from hops that had already finished). The P90 is calibrated with
   conformalized quantile regression per rail kind. Lanes whose P90 promise is off by more
   than 5 points drop from 40% to 2%; failure AUC rises from 0.61 to 0.77.
5. **Chance-constrained routing.** "Arrives within 6 hours with 90% probability" cannot be
   computed by adding hop P90s, because cut-offs make delays jump. The router samples
   whole paths through schedules, learned delays and failures (400 per candidate) and
   picks the cheapest route whose on-time probability clears the bar.
6. **A bandit for provider health and failover.** A sliding-window Beta posterior per
   operator, with the failure model's forecast as its prior, is updated from hops that
   just finished; each Monte Carlo path draws its own failure rate from it. When a hop
   does fail, the money comes back to the hop's source and the router searches again from
   there, without that operator.
7. **A service.** FastAPI with quotes (routes, risk, recommended pick and SHAP reasons per
   hop), transfers that run in the simulated world, and live hop events over
   Server-Sent Events. 43 ms p50 per full quote; tests, CI and a Docker image.

## What the evaluation says

On 2,877 held-out requests with deadlines from 1 to 48 hours, every policy chooses from
the same candidates and is executed in the same simulated world with the same seed:

| policy | on time | failed | mean cost |
|---|---|---|---|
| deadline routing on advertised SLAs | 74.8% | 3.7% | $13.68 |
| always the fastest route | 84.5% | 4.9% | $18.57 |
| Monte Carlo, 90% chance constraint | 84.5% | 3.9% | $15.85 |
| RemitRoute (+ bandit + failover) | 85.3% | 2.6% | $15.82 |
| oracle | 86.9% | 2.0% | $14.47 |

The headline: **as punctual as always buying the fastest route, at 15% lower cost, with
half the failures**, and 10.5 points more punctual than planning on advertised times.

The ablations were the most useful part, because they say what not to claim:

* **Monte Carlo over learned distributions is the big win** (+9.7 points over deadline
  routing). It knows that a SWIFT wire that "takes 4 hours" lands after the Tokyo cut-off a
  third of the time.
* **Failover adds a real +0.7 points** (95% interval +0.4 to +1.0) and cuts failures from
  3.9% to 2.6%.
* **The bandit and the live-health features add +0.2 to +0.3 each, within noise.** In this
  world outages are short (median 90 minutes) and rare, so a fast-moving posterior rarely
  changes the pick. SHAP shows health features drive the failure model during outages
  (80% of its explanation), so they matter for *predicting* failure; they just do not
  change many *decisions*.
* **The oracle gap is mostly cost**, not punctuality: it is on time 1.6 points more often
  but $1.35 cheaper, because it knows which cheap routes will happen to get through.

## What I would do next

* Off-policy evaluation of new policies on the logged data (the simulator already records
  the logging policy's propensities).
* Redis for transfer state and health windows, so the service scales past one process.
* Learn the slowdown side of outages in the bandit too, not only failures.
* Calibrate the simulator against any real hop-level data a partner could share.

## Limits

Fees, FX, calendars and cut-offs are real; hop delays, failures and outages are simulated,
and the providers are fictional. The results show the method works and how much each piece
contributes, not what a specific real corridor would see.
