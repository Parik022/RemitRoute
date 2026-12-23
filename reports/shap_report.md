# What drives the hop models (SHAP)

Mean absolute TreeSHAP contribution on 20,000 held-out hops, plus all 372 held-out hops that ran during a hidden outage. Delay model: log1p(minutes), P90. Failure model: log-odds.

## P90 delivery time

| feature | meaning | normal hops | during outages |
|---|---|---|---|
| `kind` | rail | 1.165 | 1.188 |
| `planned_p90_log` | advertised slow-case time | 0.448 | 0.430 |
| `planned_p50_log` | advertised typical time | 0.414 | 0.397 |
| `src_country` | from country | 0.060 | 0.052 |
| `dst_country` | to country | 0.055 | 0.047 |
| `local_weekday` | day of week | 0.041 | 0.033 |
| `amount_usd_log` | amount | 0.028 | 0.027 |
| `local_hour` | local time of day | 0.020 | 0.019 |
| `op_fail_rate_1h` | operator failures, last hour | 0.017 | 0.425 |
| `operator` | operator | 0.017 | 0.012 |

Share of the explanation from live operator-health features: 3% on normal hops, 21% during outages.

## Hop failure

| feature | meaning | normal hops | during outages |
|---|---|---|---|
| `kind` | rail | 0.368 | 0.259 |
| `operator` | operator | 0.248 | 0.129 |
| `prior_success` | advertised success rate | 0.146 | 0.084 |
| `op_fail_rate_24h` | operator failures, last day | 0.141 | 0.267 |
| `op_slow_ratio_1h` | operator slowness, last hour | 0.128 | 0.546 |
| `op_slow_ratio_24h` | operator slowness, last day | 0.120 | 0.140 |
| `local_hour` | local time of day | 0.111 | 0.090 |
| `op_fail_rate_1h` | operator failures, last hour | 0.108 | 1.857 |
| `amount_usd_log` | amount | 0.108 | 0.084 |
| `op_n_24h` | operator traffic, last day | 0.095 | 0.498 |

Share of the explanation from live operator-health features: 35% on normal hops, 80% during outages.
