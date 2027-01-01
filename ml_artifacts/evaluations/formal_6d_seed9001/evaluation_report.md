| Model | Family | Episodes | Avg Reward (SE) | 95% CI | Win% | Oracle Agree | MAE | Regret | Train(s) | Latency(ms) | Illegal |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random AI | `random_baseline` | 2000 | -0.4495 (±0.0280) | [-0.5043, -0.3947] | 31.55% | N/A | N/A | N/A | N/A | 0.1368 | 0 |
| Basic Strategy AI | `rule_based` | 2000 | -0.0450 (±0.0241) | [-0.0923, +0.0023] | 42.76% | N/A | N/A | N/A | N/A | 0.1595 | 0 |
| EV Maximizer AI (DP Approx) | `math_dp_approx` | 2000 | -0.0540 (±0.0242) | [-0.1014, -0.0066] | 42.31% | N/A | N/A | N/A | N/A | 1.4367 | 0 |
| Supervised Neural AI | `supervised_nn` | 2000 | -0.0455 (±0.0223) | [-0.0891, -0.0019] | 43.74% | 86.45% | 0.1514 | 0.0349 | 1.48 | 0.2071 | 0 |
| Tabular Q-Learning | `tabular_rl` | 2000 | -0.1580 (±0.0257) | [-0.2084, -0.1076] | 40.29% | N/A | N/A | N/A | 23.09 | 0.0256 | 0 |
| DQN AI | `deep_rl` | 2000 | -0.1340 (±0.0242) | [-0.1814, -0.0866] | 40.66% | 77.42% | 0.3995 | 0.0743 | 50.52 | 0.2510 | 0 |
