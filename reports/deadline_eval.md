# Deadline routing: held-out evaluation

Requests from the last two simulated months, each with a deadline of 1, 3, 8, 24 or 48 hours. Each policy's route is executed in the simulator with the same random numbers.

| policy | requests | on time | failed | mean cost (USD) | mean cost (% of send) |
|---|---|---|---|---|---|
| static_deadline | 2888 | 74.9% | 3.2% | 14.28 | 4.03% |
| ml_p50_deadline | 2888 | 75.9% | 3.2% | 14.57 | 4.10% |
| mc_90 | 2888 | 84.2% | 3.4% | 16.45 | 4.51% |
| fastest | 2888 | 84.0% | 4.8% | 19.19 | 5.09% |

## On-time rate by deadline

| policy | 1 h | 3 h | 8 h | 24 h | 48 h |
|---|---|---|---|---|---|
| static_deadline | 60.5% | 71.4% | 80.6% | 77.8% | 84.5% |
| ml_p50_deadline | 64.2% | 71.8% | 80.8% | 79.0% | 84.2% |
| mc_90 | 73.3% | 79.9% | 87.2% | 88.6% | 92.6% |
| fastest | 73.8% | 79.3% | 86.9% | 87.9% | 92.4% |
