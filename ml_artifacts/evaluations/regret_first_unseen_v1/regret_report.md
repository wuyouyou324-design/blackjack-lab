# Blackjack Lab — Regret-First Evaluation Report

- **Dataset**: `ml_artifacts/datasets/unseen_eval_v1` (`dataset_v1.1`, split=`unseen`, n=150: exact=73, hybrid/MC=77)
- **Oracle**: `Blackjack 1.1` (`mode=auto`, `num_simulations=2000`, MC action mean SE=`0.025862`, max SE=`0.053881`)
- **Leakage Verified**: `True` | **Paired Live Eval**: `0` shoes (`eval_seed=9001`)

## Primary Metrics: Single-Decision Regret (vs Blackjack 1.1 Oracle)

| Model | Family | Mode | Mean Regret | Median | p95 | 95% Boot CI | Agree (Strict / Noise) | MAE / RMSE | Illegal |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random AI | `random_baseline` | `exact` | 0.3254 | 0.1396 | 1.5080 | [0.2560, 0.4041] | 33.33% / 36.67% | — / — | 0 |
| Basic Strategy AI | `rule_based` | `exact` | 0.0020 | 0.0000 | 0.0000 | [0.0005, 0.0038] | 95.33% / 96.67% | — / — | 0 |
| EV Maximizer AI (DP Approx) | `math_dp_approx` | `exact` | 0.0003 | 0.0000 | 0.0000 | [0.0000, 0.0010] | 99.33% / 100.00% | 0.0051 / 0.0145 | 0 |
| Supervised Neural AI | `supervised_nn` | `exact` | 0.0382 | 0.0000 | 0.1975 | [0.0209, 0.0588] | 76.67% / 78.67% | 0.1877 / 0.2567 | 0 |
| Tabular Q-Learning | `tabular_rl` | `exact` | 0.1464 | 0.0000 | 0.7241 | [0.1027, 0.1948] | 56.67% / 60.67% | 0.3649 / 0.4664 | 0 |
| DQN AI | `deep_rl` | `exact` | 0.1007 | 0.0000 | 0.5392 | [0.0714, 0.1335] | 60.00% / 62.00% | 0.5118 / 0.7544 | 0 |

## Secondary Metrics: Full-Hand Simulated Reward Validation (Paired Shoes)

| Model | Family | Episodes | Avg Reward (±SE) | 95% t-CI | Win% | Latency Mean / p95 (ms) | Illegal Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |

## Exact Oracle vs Hybrid Monte Carlo Regret

| Model | Exact n | Exact Mean Regret | Exact Agree | Hybrid/MC n | Hybrid Mean Regret | Hybrid Agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random AI | 73 | 0.4102 | 38.36% | 77 | 0.2450 | 28.57% |
| Basic Strategy AI | 73 | 0.0007 | 97.26% | 77 | 0.0033 | 93.51% |
| EV Maximizer AI (DP Approx) | 73 | 0.0000 | 100.00% | 77 | 0.0007 | 98.70% |
| Supervised Neural AI | 73 | 0.0415 | 80.82% | 77 | 0.0351 | 72.73% |
| Tabular Q-Learning | 73 | 0.1619 | 64.38% | 77 | 0.1316 | 49.35% |
| DQN AI | 73 | 0.0969 | 68.49% | 77 | 0.1043 | 51.95% |

## Paired Difference Tests (Regret per Decision)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Supervised Neural AI − Random AI | 150 | -0.2872 | 0.0388 | [-0.3638, -0.2105] | [-0.3655, -0.2151] | 0 | `statistically_distinguishable` |
| Supervised Neural AI − Basic Strategy AI | 150 | +0.0362 | 0.0099 | [+0.0167, +0.0557] | [+0.0190, +0.0567] | 0.000331 | `statistically_distinguishable` |
| Supervised Neural AI − EV Maximizer AI (DP Approx) | 150 | +0.0379 | 0.0098 | [+0.0184, +0.0573] | [+0.0205, +0.0585] | 0.000176 | `statistically_distinguishable` |
| Supervised Neural AI − Tabular Q-Learning | 150 | -0.1082 | 0.0239 | [-0.1553, -0.0610] | [-0.1574, -0.0636] | 1.2e-05 | `statistically_distinguishable` |
| Supervised Neural AI − DQN AI | 150 | -0.0625 | 0.0153 | [-0.0926, -0.0323] | [-0.0932, -0.0335] | 7e-05 | `statistically_distinguishable` |
| Basic Strategy AI − EV Maximizer AI (DP Approx) | 150 | +0.0017 | 0.0008 | [+0.0002, +0.0032] | [+0.0004, +0.0034] | 0.03137 | `statistically_distinguishable` |
| Basic Strategy AI − DQN AI | 150 | -0.0987 | 0.0156 | [-0.1295, -0.0678] | [-0.1316, -0.0696] | 0 | `statistically_distinguishable` |
| Basic Strategy AI − Tabular Q-Learning | 150 | -0.1444 | 0.0240 | [-0.1919, -0.0969] | [-0.1929, -0.1005] | 0 | `statistically_distinguishable` |
| EV Maximizer AI (DP Approx) − DQN AI | 150 | -0.1003 | 0.0156 | [-0.1311, -0.0696] | [-0.1332, -0.0711] | 0 | `statistically_distinguishable` |
| EV Maximizer AI (DP Approx) − Tabular Q-Learning | 150 | -0.1460 | 0.0240 | [-0.1934, -0.0987] | [-0.1945, -0.1023] | 0 | `statistically_distinguishable` |
| DQN AI − Tabular Q-Learning | 150 | -0.0457 | 0.0286 | [-0.1022, +0.0108] | [-0.1031, +0.0099] | 0.1122 | `insufficient_evidence` |

## Paired Difference Tests (Reward per Episode)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |

## Error Concentration Diagnosis

| Model | Concentration Type | Disagreements | Low (<0.02) % of Errors / Regret | High (>=0.10) % of Errors / Regret | Top 10% Error Share |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Random AI | `dominated_by_few_high_impact_blunders` | 100 | 3.0% / 0.1% | 81.0% / 98.1% | 34.2% |
| Basic Strategy AI | `mixed_moderate_and_high_impact_errors` | 7 | 14.3% / 0.5% | 0.0% / 0.0% | 22.3% |
| EV Maximizer AI (DP Approx) | `mixed_moderate_and_high_impact_errors` | 1 | 0.0% / 0.0% | 0.0% / 0.0% | 100.0% |
| Supervised Neural AI | `dominated_by_few_high_impact_blunders` | 35 | 8.6% / 0.5% | 48.6% / 84.5% | 45.8% |
| Tabular Q-Learning | `dominated_by_few_high_impact_blunders` | 65 | 6.2% / 0.2% | 67.7% / 94.7% | 37.7% |
| DQN AI | `dominated_by_few_high_impact_blunders` | 60 | 8.3% / 0.3% | 68.3% / 93.0% | 30.4% |
