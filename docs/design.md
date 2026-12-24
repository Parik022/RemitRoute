# RemitRoute design (v1.0, 23 Dec 2026)

## Problem
Given a sender in country A, a receiver in country B (or the same country), an amount and a
departure time, return the set of routes that are best on **cost** and **arrival time**,
track every hop, and (from week 2) promise a delivery time with a calibrated P90.

## Graph schema
**Nodes** are accounts that hold money in one currency.

| kind | id pattern | example |
|---|---|---|
| sender / receiver | `SENDER:US`, `RECEIVER:JP` | the father, the child |
| bank | `BANK1:US` (internationally connected), `BANK2:JP` (local) | |
| correspondent | `CORR:SG` (hub countries only) | intermediary for non-hub pairs |
| MTO pool | `MTO-Alpha:US` | prefunded pool of a money-transfer operator |
| stablecoin | `USDC` | one global on-chain node |

**Edges** are hops. Attributes:

| attribute | meaning |
|---|---|
| `kind`, `provider` | rail or product (FedNow, SWIFT, MTO book transfer, USDC on-ramp) |
| `schedule` | when the hop can start: 24x7, or business days between open and cut-off in local time, with real public holidays and each country's weekend |
| `arrival_schedule` | optional: when the receiving side credits (wires landing at night wait for the morning) |
| `p50_min`, `p90_min` | latency; replaced by LightGBM quantile predictions in week 2 |
| `fixed_fee_usd`, `pct_fee` | fees taken from the amount on the hop |
| `fx_margin` | spread vs mid-market on cross-currency hops |
| `success_prob` | prior; replaced by a classifier plus a sliding-window bandit |
| `max_amount_usd`, `min_kyc_tier` | hard limits |

The world today: 16 countries on 5 continents, 109 nodes, 964 edges. Rails: FedNow, ACH,
Interac, SPEI, Pix, Faster Payments, Bacs, SEPA Instant / SCT, NIP, PesaLink, Aani, UAEFTS,
UPI, NEFT, InstaPay, PESONet, FAST, GIRO, Zengin, NPP, BECS, PayShap. SWIFT with six hubs
(US, GB, DE, AE, SG, JP), three fictional MTOs, and USDC ramps.

## Router
Multi-criteria label setting (Martins). Label = (arrival, amount) at a node. Exact because
every hop is FIFO in time and non-decreasing in amount, and caps are checked on the send
amount before the search. Output: the full Pareto set, then `pick()` chooses fastest,
cheapest, balanced (cost + lambda x hours) or deadline.
Verified against NetworkX (static graphs) and brute-force enumeration (time-dependent,
multi-currency graphs). Search runs on the corridor view (origin, destination, hub correspondents, USDC):
p50 1.7 ms, p99 4.2 ms per query over all 240 corridors, single-threaded Python.

## Simulator (src/remitroute/simulator.py)
Hidden per-operator outages (Poisson starts, lognormal lengths), weekly drift in success
rates, congestion near cut-offs and before holidays, weekend slowdowns and compliance holds
on MTOs, lognormal hop latency. Demand follows weighted corridors with a diurnal pattern.
The logging policy is epsilon-greedy over the customer's Pareto set and logs propensities
for off-policy evaluation.

## Risk-aware routing (src/remitroute/risk.py)
Candidates = Pareto sets under static priors, learned P50 and learned P90. Each candidate's
hops are forecast at their planned start (LightGBM q50 + conformal q90 -> lognormal), then
400-500 whole-path samples are drawn through schedules and failures. Pick the cheapest
route with P(delivered by deadline) >= confidence, else the most reliable.

## Operator health bandit (src/remitroute/bandit.py)
Per operator (an MTO, a bank's wire desk, a rail in one country, the stablecoin ramp), a
Beta posterior on the failure rate: prior = the LightGBM failure forecast worth k = 30 hops,
evidence = failures among hops that finished in the last 45 minutes (fleet log plus our own
transfers). Old evidence leaves the window, so the estimate recovers after an outage
(sliding-window Thompson sampling for non-stationary bandits). Each Monte Carlo path draws
its own failure rate from the posterior, so thin or bad evidence widens the on-time
distribution and the chance constraint steers away, with no hand-tuned circuit breaker.

## Failover (src/remitroute/failover.py)
A failed hop returns the money (fees refunded) to the hop's source account at the time the
failure is known. The router then searches again from that account, without the operator
that failed, picking the fastest route (at most two re-routes). If that account has no way
out (an operator's own pool), the operator reverses the transfer to the sender's bank after
REFUND_MINUTES (60, an assumption) and the search restarts there. Every hop emits an event
(ready, start, end, amounts, attempt number), which is also what the API streams.

## Service (src/remitroute/service.py)
FastAPI. `POST /v1/quotes` returns the Pareto routes with Monte Carlo risk, the
recommended route and per-hop SHAP reasons. `POST /v1/transfers` executes in the simulated
world and replays on an accelerated clock; `GET /v1/transfers/{id}` and the SSE stream
`/events` show where the money is. Finished hops feed the bandit. State is in
SQLite, so workers on one machine share it; Postgres is the step to several machines.

## Payments core (src/remitroute/payments.py)
A transfer, its events and its ledger postings commit together. The simulated outcome is
computed before anything is written, so a request that loses a race on its Idempotency-Key is
discarded without side effects. Journals sum to zero per currency; conversions pass through an
FX account; triggers reject updates and deletes; refunds post negated journals. A real system
would commit each hop as its partner confirms it, with an outbox for the partner calls.

## Compliance (hard constraints, applied before search)
Per-country outbound caps (India LRS USD 250k, a Nigeria FX cap), KYC tiers (stablecoin
and larger MTO amounts need full KYC), blocked corridors, blocked rails.

## Data plan
* Real: public holidays (`holidays` package), rail hours and cut-offs, weekends, daily FX
  from Fed H.10 (10 currencies, vendored in data/fx) and the AED peg.
* Real: World Bank RPW corridor prices (data/rpw/corridor_costs.csv). Per corridor: bank
  median (SWIFT first leg) and MTO quotes at the 25th/50th/75th cost percentiles (MTO-Alpha,
  Beta, Gamma). Fee = fixed + pct x amount solved from the USD 200 and 500 quotes.
* Simulated (and said so): hop-level delays, failures, outages, congestion near cut-offs,
  drift in success rates. The router never sees the hidden state.

## Metrics
Cost in USD and % of send, arrival time, P90 coverage, deadline hit rate, failure rate,
gap to an oracle. Five policies plus an oracle and four ablations are compared on the same
2,877 held-out requests with paired bootstrap intervals (reports/policy_eval.md).

## Out of scope (future work)
C++/Rust planner, Kafka, GNNs, reinforcement learning, LLM agents.
