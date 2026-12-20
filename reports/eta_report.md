# Hop delivery-time and success models

Time-based split on hop start: train 267,769 hops (8 months), calibration 66,695 (2 months), test 68,353 (last 2 months, 372 during hidden outages).

## P50 (typical delivery time)

| model | MAE (min) | median abs err (min) | MAE during outages (min) |
|---|---|---|---|
| static_prior | 122.2 | 0.94 | 463.1 |
| lightgbm_no_health | 119.8 | 1.02 | 461.4 |
| lightgbm | 119.8 | 1.02 | 450.9 |

## P90 promise (target coverage 90%)

| model | coverage | coverage during outages | pinball (log) | median promise (min) |
|---|---|---|---|---|
| static_prior | 87.6% | 44.6% | 0.1952 | 5.0 |
| lightgbm_no_health | 89.5% | 42.5% | 0.1843 | 6.8 |
| lightgbm_raw | 89.4% | 62.1% | 0.1835 | 6.7 |
| lightgbm_cqr_global | 90.1% | 64.2% | 0.1834 | 7.0 |
| lightgbm_cqr_mondrian | 90.2% | 64.2% | 0.1835 | 6.7 |

## P90 calibration lane by lane (rail, from-country, to-country; lanes with 100+ test hops)

| model | lanes | mean gap from 90% | lanes off by more than 5 points |
|---|---|---|---|
| static_prior | 94 | 5.4% | 40% |
| lightgbm_cqr_global | 94 | 1.5% | 2% |
| lightgbm_cqr_mondrian | 94 | 1.6% | 2% |
| lightgbm_no_health | 94 | 1.5% | 4% |

## Hop failure

| model | AUC | log loss | Brier | mean predicted fail in outages | actual |
|---|---|---|---|---|---|
| static_prior | 0.607 | 0.0657 | 0.0117 | 0.5% | 63.2% |
| lightgbm | 0.768 | 0.0577 | 0.0112 | 19.7% | 63.2% |

## P90 coverage by edge kind (test)

| kind | hops | CQR global | CQR per kind |
|---|---|---|---|
| USDC on-ramp | 878 | 86.8% | 89.1% |
| Interac e-Transfer payout | 225 | 87.1% | 90.7% |
| Faster Payments pay-in | 2,188 | 88.4% | 88.8% |
| Aani payout | 252 | 88.5% | 90.5% |
| PayShap payout | 256 | 88.7% | 89.5% |
| SWIFT | 3,814 | 88.8% | 89.9% |
| FAST payout | 233 | 88.8% | 88.4% |
| NIP payout | 1,510 | 88.9% | 88.2% |
| Interac e-Transfer pay-in | 890 | 88.9% | 89.2% |
| MTO-Gamma book transfer | 2,574 | 88.9% | 89.5% |
| Pix payout | 885 | 89.3% | 89.9% |
| NPP / Osko pay-in | 674 | 89.5% | 89.5% |
| FAST pay-in | 951 | 89.6% | 90.9% |
| NPP / Osko payout | 260 | 89.6% | 90.8% |
| NIP | 302 | 89.7% | 89.7% |
| InstaPay payout | 3,051 | 89.8% | 88.9% |
| SPEI | 285 | 89.8% | 91.6% |
| ACH pay-in | 444 | 89.9% | 91.2% |
| UPI pay-in | 287 | 89.9% | 88.2% |
| MTO-Beta book transfer | 3,880 | 90.0% | 90.5% |
| Zengin (24x7) payout | 831 | 90.3% | 91.1% |
| FedNow | 319 | 90.3% | 89.3% |
| MTO-Alpha book transfer | 13,141 | 90.3% | 90.6% |
| Aani pay-in | 3,084 | 90.4% | 89.2% |
| UPI payout | 6,846 | 90.6% | 90.3% |
| Zengin (24x7) pay-in | 397 | 90.7% | 90.2% |
| UPI | 1,154 | 90.7% | 90.3% |
| Faster Payments payout | 271 | 90.8% | 90.8% |
| NIP pay-in | 229 | 90.8% | 89.5% |
| SEPA Instant pay-in | 1,355 | 90.8% | 90.7% |
| FedNow pay-in | 7,172 | 91.0% | 90.2% |
| SEPA Instant | 234 | 91.0% | 87.2% |
| PesaLink payout | 1,088 | 91.1% | 90.9% |
| Faster Payments | 305 | 91.1% | 90.8% |
| SPEI payout | 2,403 | 91.3% | 90.8% |
| SEPA Instant payout | 935 | 91.3% | 92.4% |
| PesaLink | 244 | 91.4% | 91.4% |
| PesaLink pay-in | 242 | 91.7% | 92.1% |
| SPEI pay-in | 219 | 92.2% | 90.4% |
| PayShap pay-in | 457 | 92.3% | 92.3% |
| InstaPay | 216 | 92.6% | 90.7% |
| InstaPay pay-in | 285 | 93.0% | 93.7% |
| USDC off-ramp | 842 | 93.0% | 93.6% |
| FedNow payout | 276 | 93.1% | 94.2% |

## Top P90 features (gain share)

- kind: 44.7%
- planned_p50_log: 21.9%
- planned_p90_log: 16.2%
- dst_country: 2.6%
- src_country: 2.3%
- amount_usd_log: 1.8%
- local_hour: 1.7%
- op_slow_ratio_1h: 1.6%
- op_slow_ratio_24h: 1.5%
- op_n_24h: 1.3%
