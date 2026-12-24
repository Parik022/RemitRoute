# Routing policies: held-out evaluation

2877 requests from the last two simulated months (in time order), each with a deadline of 1, 3, 8, 24 or 48 hours. All policies choose from the same candidate set and are executed in the simulated world with the same seed. Intervals are 95% bootstrap over requests; 'vs mc_90' is the paired difference in on-time rate, with its 95% interval.

## Main policies

| policy | on time (95% CI) | vs mc_90 | failed | re-routed | mean cost | mean hours |
|---|---|---|---|---|---|---|
| static_deadline | 74.8% (73.2% to 76.4%) | -9.7% (-10.8% to -8.5%) | 3.7% | 0.0% | $13.68 (4.17%) | 12.9 |
| fastest | 84.5% (83.2% to 85.8%) | +0.0% (-0.6% to +0.6%) | 4.9% | 0.0% | $18.57 (5.24%) | 6.1 |
| ml_p50 | 76.6% (75.0% to 78.1%) | -7.9% (-9.0% to -6.9%) | 3.7% | 0.0% | $13.98 (4.23%) | 12.5 |
| mc_90 | 84.5% (83.2% to 85.7%) | +0.0% (+0.0% to +0.0%) | 3.9% | 0.0% | $15.85 (4.62%) | 8.6 |
| remitroute | 86.3% (85.1% to 87.5%) | +1.8% (+1.3% to +2.4%) | 0.4% | 3.5% | $15.82 (4.62%) | 8.9 |
| oracle | 86.9% (85.6% to 88.1%) | +2.4% (+1.8% to +2.9%) | 2.0% | 0.0% | $14.47 (4.33%) | 9.3 |

## Ablations

| policy | on time (95% CI) | vs mc_90 | failed | re-routed | mean cost | mean hours |
|---|---|---|---|---|---|---|
| mc_90 | 84.5% (83.2% to 85.7%) | +0.0% (+0.0% to +0.0%) | 3.9% | 0.0% | $15.85 (4.62%) | 8.6 |
| remitroute | 86.3% (85.1% to 87.5%) | +1.8% (+1.3% to +2.4%) | 0.4% | 3.5% | $15.82 (4.62%) | 8.9 |
| mc_90_no_health | 84.8% (83.5% to 86.0%) | +0.3% (-0.0% to +0.6%) | 4.1% | 0.0% | $15.86 (4.62%) | 8.2 |
| mc_90_no_conformal | 84.4% (83.1% to 85.7%) | -0.1% (-0.3% to +0.1%) | 3.9% | 0.0% | $15.75 (4.61%) | 9.1 |
| mc_90_failover | 86.2% (85.0% to 87.4%) | +1.7% (+1.3% to +2.2%) | 0.4% | 3.6% | $15.85 (4.62%) | 9.0 |
| mc_90_bandit | 84.7% (83.4% to 85.9%) | +0.2% (-0.0% to +0.5%) | 3.9% | 0.0% | $15.82 (4.62%) | 8.5 |
| no_refund_retry | 85.3% (84.0% to 86.6%) | +0.8% (+0.5% to +1.3%) | 2.6% | 1.2% | $15.82 (4.62%) | 8.7 |
| fastest_failover | 87.2% (86.0% to 88.4%) | +2.7% (+2.1% to +3.3%) | 0.4% | 4.6% | $18.57 (5.24%) | 6.5 |

## On-time rate by deadline

| policy | 1 h | 3 h | 8 h | 24 h | 48 h |
|---|---|---|---|---|---|
| static_deadline | 60.5% | 74.0% | 75.8% | 78.1% | 85.0% |
| fastest | 72.2% | 83.1% | 84.6% | 89.7% | 92.4% |
| ml_p50 | 64.6% | 75.4% | 77.4% | 80.5% | 84.3% |
| mc_90 | 72.4% | 82.4% | 84.4% | 90.6% | 92.1% |
| remitroute | 72.7% | 84.6% | 86.5% | 92.8% | 94.3% |
| oracle | 74.1% | 84.5% | 86.9% | 92.6% | 95.4% |
| mc_90_no_health | 72.0% | 82.7% | 84.9% | 90.4% | 93.1% |
| mc_90_no_conformal | 72.4% | 82.4% | 84.2% | 90.9% | 91.6% |
| mc_90_failover | 72.7% | 84.6% | 86.5% | 93.0% | 93.4% |
| mc_90_bandit | 72.4% | 82.5% | 84.6% | 90.4% | 92.9% |
| no_refund_retry | 72.7% | 83.1% | 85.5% | 91.4% | 93.2% |
| fastest_failover | 72.5% | 85.2% | 87.6% | 94.0% | 95.9% |

Run time 279 s, 400 Monte Carlo paths per candidate.
