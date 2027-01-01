# Blackjack Lab — Regret-First Evaluation Report

- **Dataset**: `ml_artifacts/datasets/formal_6d` (`dataset_v1.0`, split=`test`, n=155: exact=118, hybrid/MC=37)
- **Oracle**: `Blackjack 1.1` (`mode=auto`, `num_simulations=500`, MC action mean SE=`0.049205`, max SE=`0.109767`)
- **Leakage Verified**: `True` | **Paired Live Eval**: `2000` shoes (`eval_seed=9001`)

## Primary Metrics: Single-Decision Regret (vs Blackjack 1.1 Oracle)

| Model | Family | Mode | Mean Regret | Median | p95 | 95% Boot CI | Agree (Strict / Noise) | MAE / RMSE | Illegal |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random AI | `random_baseline` | `exact` | 0.3705 | 0.1298 | 1.5477 | [0.2908, 0.4592] | 41.94% / 42.58% | — / — | 0 |
| Basic Strategy AI | `rule_based` | `reconstructed_legacy_v1.0` | 0.0022 | 0.0000 | 0.0000 | [0.0001, 0.0055] | 96.13% / 96.77% | — / — | 0 |
| EV Maximizer AI (DP Approx) | `math_dp_approx` | `skipped_missing_exact_cards` | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Supervised Neural AI | `supervised_nn` | `exact` | 0.0349 | 0.0000 | 0.2569 | [0.0159, 0.0580] | 86.45% / 89.03% | 0.1514 / 0.2271 | 0 |
| Tabular Q-Learning | `tabular_rl` | `exact,exact_except_ten_face_alias` | 0.0661 | 0.0000 | 0.3753 | [0.0402, 0.0969] | 78.06% / 79.35% | 0.4237 / 0.5400 | 0 |
| DQN AI | `deep_rl` | `exact` | 0.0743 | 0.0000 | 0.3740 | [0.0449, 0.1075] | 77.42% / 78.06% | 0.3995 / 0.5842 | 0 |

## Secondary Metrics: Full-Hand Simulated Reward Validation (Paired Shoes)

| Model | Family | Episodes | Avg Reward (±SE) | 95% t-CI | Win% | Latency Mean / p95 (ms) | Illegal Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random AI | `random_baseline` | 2000 | -0.4495 (±0.0280) | [-0.5043, -0.3947] | 31.55% | 0.138 / 0.239 | 0.00% |
| Basic Strategy AI | `rule_based` | 2000 | -0.0450 (±0.0241) | [-0.0923, +0.0023] | 42.76% | 0.164 / 0.264 | 0.00% |
| EV Maximizer AI (DP Approx) | `math_dp_approx` | 2000 | -0.0540 (±0.0242) | [-0.1014, -0.0066] | 42.31% | 1.324 / 2.366 | 0.00% |
| Supervised Neural AI | `supervised_nn` | 2000 | -0.0455 (±0.0223) | [-0.0892, -0.0018] | 43.74% | 0.190 / 0.225 | 0.00% |
| Tabular Q-Learning | `tabular_rl` | 2000 | -0.1580 (±0.0257) | [-0.2085, -0.1075] | 40.29% | 0.026 / 0.030 | 0.00% |
| DQN AI | `deep_rl` | 2000 | -0.1340 (±0.0242) | [-0.1814, -0.0866] | 40.66% | 0.206 / 0.240 | 0.00% |

## Exact Oracle vs Hybrid Monte Carlo Regret

| Model | Exact n | Exact Mean Regret | Exact Agree | Hybrid/MC n | Hybrid Mean Regret | Hybrid Agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random AI | 118 | 0.3693 | 40.68% | 37 | 0.3742 | 45.95% |
| Basic Strategy AI | 118 | 0.0009 | 96.61% | 37 | 0.0062 | 94.59% |
| Supervised Neural AI | 118 | 0.0221 | 94.07% | 37 | 0.0759 | 62.16% |
| Tabular Q-Learning | 118 | 0.0590 | 83.05% | 37 | 0.0889 | 62.16% |
| DQN AI | 118 | 0.0642 | 82.20% | 37 | 0.1067 | 62.16% |

## Paired Difference Tests (Regret per Decision)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Supervised Neural AI − Random AI | 155 | -0.3356 | 0.0446 | [-0.4237, -0.2474] | [-0.4270, -0.2524] | 0 | `statistically_distinguishable` |
| Supervised Neural AI − Basic Strategy AI | 155 | +0.0328 | 0.0106 | [+0.0119, +0.0537] | [+0.0141, +0.0555] | 0.002304 | `statistically_distinguishable` |
| Supervised Neural AI − Tabular Q-Learning | 155 | -0.0312 | 0.0158 | [-0.0623, -0.0000] | [-0.0629, -0.0009] | 0.04986 | `statistically_distinguishable` |
| Supervised Neural AI − DQN AI | 155 | -0.0394 | 0.0166 | [-0.0722, -0.0065] | [-0.0731, -0.0097] | 0.01907 | `statistically_distinguishable` |
| Basic Strategy AI − DQN AI | 155 | -0.0722 | 0.0167 | [-0.1052, -0.0391] | [-0.1054, -0.0431] | 2.9e-05 | `statistically_distinguishable` |
| Basic Strategy AI − Tabular Q-Learning | 155 | -0.0639 | 0.0148 | [-0.0931, -0.0348] | [-0.0946, -0.0381] | 2.6e-05 | `statistically_distinguishable` |
| DQN AI − Tabular Q-Learning | 155 | +0.0082 | 0.0207 | [-0.0326, +0.0490] | [-0.0313, +0.0487] | 0.6911 | `insufficient_evidence` |

## Paired Difference Tests (Reward per Episode)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Supervised Neural AI − Random AI | 2000 | +0.4040 | 0.0360 | [+0.3335, +0.4745] | [+0.3330, +0.4745] | 0 | `statistically_distinguishable` |
| Supervised Neural AI − Basic Strategy AI | 2000 | -0.0005 | 0.0328 | [-0.0648, +0.0638] | [-0.0630, +0.0635] | 0.9878 | `insufficient_evidence` |
| Supervised Neural AI − EV Maximizer AI (DP Approx) | 2000 | +0.0085 | 0.0322 | [-0.0546, +0.0716] | [-0.0535, +0.0700] | 0.7916 | `insufficient_evidence` |
| Supervised Neural AI − Tabular Q-Learning | 2000 | +0.1125 | 0.0333 | [+0.0471, +0.1779] | [+0.0480, +0.1780] | 0.000754 | `statistically_distinguishable` |
| Supervised Neural AI − DQN AI | 2000 | +0.0885 | 0.0326 | [+0.0245, +0.1525] | [+0.0230, +0.1515] | 0.006744 | `statistically_distinguishable` |
| Basic Strategy AI − EV Maximizer AI (DP Approx) | 2000 | +0.0090 | 0.0332 | [-0.0561, +0.0741] | [-0.0565, +0.0735] | 0.7865 | `insufficient_evidence` |
| Basic Strategy AI − DQN AI | 2000 | +0.0890 | 0.0337 | [+0.0229, +0.1551] | [+0.0190, +0.1520] | 0.008372 | `statistically_distinguishable` |
| Basic Strategy AI − Tabular Q-Learning | 2000 | +0.1130 | 0.0343 | [+0.0457, +0.1803] | [+0.0470, +0.1790] | 0.001012 | `statistically_distinguishable` |
| EV Maximizer AI (DP Approx) − DQN AI | 2000 | +0.0800 | 0.0342 | [+0.0129, +0.1471] | [+0.0120, +0.1445] | 0.01949 | `statistically_distinguishable` |
| EV Maximizer AI (DP Approx) − Tabular Q-Learning | 2000 | +0.1040 | 0.0354 | [+0.0346, +0.1734] | [+0.0355, +0.1730] | 0.003325 | `statistically_distinguishable` |
| DQN AI − Tabular Q-Learning | 2000 | +0.0240 | 0.0349 | [-0.0445, +0.0925] | [-0.0415, +0.0945] | 0.4921 | `insufficient_evidence` |

## Error Concentration Diagnosis

| Model | Concentration Type | Disagreements | Low (<0.02) % of Errors / Regret | High (>=0.10) % of Errors / Regret | Top 10% Error Share |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Random AI | `dominated_by_few_high_impact_blunders` | 90 | 3.3% / 0.1% | 88.9% / 99.1% | 29.5% |
| Basic Strategy AI | `dominated_by_few_high_impact_blunders` | 6 | 50.0% / 6.8% | 16.7% / 63.7% | 63.7% |
| Supervised Neural AI | `dominated_by_few_high_impact_blunders` | 21 | 14.3% / 0.7% | 61.9% / 93.3% | 44.4% |
| Tabular Q-Learning | `dominated_by_few_high_impact_blunders` | 34 | 2.9% / 0.0% | 79.4% / 95.9% | 35.7% |
| DQN AI | `dominated_by_few_high_impact_blunders` | 35 | 5.7% / 0.1% | 80.0% / 97.1% | 38.5% |
