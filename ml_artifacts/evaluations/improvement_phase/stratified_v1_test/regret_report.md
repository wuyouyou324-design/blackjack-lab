# Blackjack Lab — Regret-First Evaluation Report

- **Dataset**: `ml_artifacts/datasets/stratified_v1` (`dataset_v1.1`, split=`test`, n=564: exact=410, hybrid/MC=154)
- **Oracle**: `Blackjack 1.1` (`mode=auto`, `num_simulations=2000`, MC action mean SE=`0.023811`, max SE=`0.054891`)
- **Leakage Verified**: `True` | **Paired Live Eval**: `0` shoes (`eval_seed=9001`)

## Primary Metrics: Single-Decision Regret (vs Blackjack 1.1 Oracle)

| Model | Family | Mode | Mean Regret | Median | p95 | 95% Boot CI | Agree (Strict / Noise) | MAE / RMSE | Illegal |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EV Maximizer AI (DP Approx) | `math_dp_approx` | `exact` | 0.0002 | 0.0000 | 0.0000 | [0.0000, 0.0003] | 98.58% / 100.00% | 0.0027 / 0.0071 | 0 |
| Basic Strategy AI | `rule_based` | `exact` | 0.0025 | 0.0000 | 0.0155 | [0.0017, 0.0034] | 90.96% / 93.44% | — / — | 0 |
| SupNN Old Baseline (formal_6d) | `supervised_nn` | `exact` | 0.0277 | 0.0000 | 0.0935 | [0.0180, 0.0386] | 84.57% / 87.59% | 0.1552 / 0.2269 | 0 |
| SupNN A: Baseline (strat_v1) | `supervised_nn` | `exact` | 0.0517 | 0.0000 | 0.2426 | [0.0385, 0.0658] | 67.55% / 70.57% | 0.1271 / 0.1985 | 0 |
| SupNN B: Regret-Weighted | `supervised_nn` | `exact` | 0.0502 | 0.0000 | 0.2374 | [0.0369, 0.0643] | 68.79% / 71.63% | 0.1193 / 0.1942 | 0 |
| SupNN C: EV+Regret Combined | `supervised_nn` | `exact` | 0.0487 | 0.0000 | 0.2421 | [0.0357, 0.0625] | 68.44% / 71.63% | 0.1179 / 0.1944 | 0 |
| DQN A: Old Baseline | `deep_rl` | `exact` | 0.1492 | 0.0000 | 0.6251 | [0.1194, 0.1810] | 53.55% / 56.74% | 0.5700 / 0.8438 | 0 |
| DQN B: Double DQN | `deep_rl` | `exact` | 0.1191 | 0.0000 | 0.5004 | [0.1024, 0.1366] | 54.43% / 56.91% | 0.5034 / 0.6795 | 0 |
| DQN C: Sup-Init + Double DQN | `deep_rl` | `exact` | 0.0576 | 0.0000 | 0.3283 | [0.0483, 0.0674] | 59.22% / 63.30% | 0.3537 / 0.5142 | 0 |
| Tabular Q A: Old v1 (first_legal) | `tabular_rl` | `exact` | 0.1195 | 0.0000 | 0.4782 | [0.0951, 0.1465] | 59.04% / 61.88% | 0.3249 / 0.4243 | 0 |
| Tabular Q B: v1 + Safe Default | `tabular_rl` | `exact` | 0.0919 | 0.0000 | 0.4023 | [0.0736, 0.1133] | 60.82% / 63.65% | 0.3249 / 0.4243 | 0 |
| Tabular Q C: v2 Compact+Split | `tabular_rl` | `exact` | 0.0681 | 0.0000 | 0.3542 | [0.0529, 0.0860] | 67.55% / 70.04% | 0.2742 / 0.3795 | 0 |
| Random AI | `random_baseline` | `exact` | 0.2520 | 0.0893 | 0.8625 | [0.2220, 0.2838] | 34.75% / 37.23% | — / — | 0 |

## Secondary Metrics: Full-Hand Simulated Reward Validation (Paired Shoes)

| Model | Family | Episodes | Avg Reward (±SE) | 95% t-CI | Win% | Latency Mean / p95 (ms) | Illegal Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |

## Exact Oracle vs Hybrid Monte Carlo Regret

| Model | Exact n | Exact Mean Regret | Exact Agree | Hybrid/MC n | Hybrid Mean Regret | Hybrid Agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| EV Maximizer AI (DP Approx) | 410 | 0.0000 | 100.00% | 154 | 0.0006 | 94.81% |
| Basic Strategy AI | 410 | 0.0026 | 91.46% | 154 | 0.0021 | 89.61% |
| SupNN Old Baseline (formal_6d) | 410 | 0.0343 | 85.37% | 154 | 0.0102 | 82.47% |
| SupNN A: Baseline (strat_v1) | 410 | 0.0649 | 63.90% | 154 | 0.0166 | 77.27% |
| SupNN B: Regret-Weighted | 410 | 0.0626 | 65.12% | 154 | 0.0170 | 78.57% |
| SupNN C: EV+Regret Combined | 410 | 0.0593 | 65.61% | 154 | 0.0203 | 75.97% |
| DQN A: Old Baseline | 410 | 0.1779 | 53.90% | 154 | 0.0729 | 52.60% |
| DQN B: Double DQN | 410 | 0.1111 | 60.73% | 154 | 0.1405 | 37.66% |
| DQN C: Sup-Init + Double DQN | 410 | 0.0708 | 55.37% | 154 | 0.0225 | 69.48% |
| Tabular Q A: Old v1 (first_legal) | 410 | 0.1164 | 63.17% | 154 | 0.1277 | 48.05% |
| Tabular Q B: v1 + Safe Default | 410 | 0.0888 | 64.63% | 154 | 0.1003 | 50.65% |
| Tabular Q C: v2 Compact+Split | 410 | 0.0776 | 67.07% | 154 | 0.0428 | 68.83% |
| Random AI | 410 | 0.2626 | 35.85% | 154 | 0.2236 | 31.82% |

## Paired Difference Tests (Regret per Decision)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SupNN A: Baseline (strat_v1) − EV Maximizer AI (DP Approx) | 564 | +0.0516 | 0.0069 | [+0.0381, +0.0650] | [+0.0384, +0.0656] | 0 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Basic Strategy AI | 564 | +0.0493 | 0.0069 | [+0.0358, +0.0628] | [+0.0361, +0.0632] | 0 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − SupNN Old Baseline (formal_6d) | 564 | +0.0240 | 0.0056 | [+0.0130, +0.0351] | [+0.0131, +0.0351] | 2.4e-05 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − SupNN B: Regret-Weighted | 564 | +0.0016 | 0.0011 | [-0.0005, +0.0037] | [-0.0004, +0.0036] | 0.1327 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − SupNN C: EV+Regret Combined | 564 | +0.0031 | 0.0018 | [-0.0004, +0.0066] | [-0.0001, +0.0066] | 0.08008 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − DQN A: Old Baseline | 564 | -0.0975 | 0.0160 | [-0.1288, -0.0661] | [-0.1302, -0.0683] | 0 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − DQN B: Double DQN | 564 | -0.0674 | 0.0097 | [-0.0865, -0.0483] | [-0.0867, -0.0484] | 0 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − DQN C: Sup-Init + Double DQN | 564 | -0.0059 | 0.0062 | [-0.0181, +0.0064] | [-0.0183, +0.0062] | 0.3492 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − Tabular Q A: Old v1 (first_legal) | 564 | -0.0677 | 0.0144 | [-0.0960, -0.0395] | [-0.0975, -0.0400] | 3e-06 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q B: v1 + Safe Default | 564 | -0.0402 | 0.0118 | [-0.0635, -0.0169] | [-0.0647, -0.0182] | 0.000741 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q C: v2 Compact+Split | 564 | -0.0163 | 0.0095 | [-0.0349, +0.0022] | [-0.0362, +0.0016] | 0.08449 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − Random AI | 564 | -0.2002 | 0.0167 | [-0.2329, -0.1675] | [-0.2338, -0.1695] | 0 | `statistically_distinguishable` |
| Basic Strategy AI − EV Maximizer AI (DP Approx) | 564 | +0.0023 | 0.0004 | [+0.0014, +0.0032] | [+0.0015, +0.0032] | 0 | `statistically_distinguishable` |

## Paired Difference Tests (Reward per Episode)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |

## Error Concentration Diagnosis

| Model | Concentration Type | Disagreements | Low (<0.02) % of Errors / Regret | High (>=0.10) % of Errors / Regret | Top 10% Error Share |
| :--- | :--- | ---: | ---: | ---: | ---: |
| EV Maximizer AI (DP Approx) | `dominated_by_many_low_impact_disagreements` | 8 | 75.0% / 43.6% | 0.0% / 0.0% | 34.3% |
| Basic Strategy AI | `mixed_moderate_and_high_impact_errors` | 51 | 47.1% / 15.1% | 0.0% / 0.0% | 33.6% |
| SupNN Old Baseline (formal_6d) | `dominated_by_few_high_impact_blunders` | 87 | 31.0% / 1.6% | 31.0% / 86.9% | 47.7% |
| SupNN A: Baseline (strat_v1) | `dominated_by_few_high_impact_blunders` | 183 | 21.9% / 1.2% | 30.0% / 84.0% | 53.2% |
| SupNN B: Regret-Weighted | `dominated_by_few_high_impact_blunders` | 176 | 22.2% / 1.2% | 29.5% / 84.2% | 52.2% |
| SupNN C: EV+Regret Combined | `dominated_by_few_high_impact_blunders` | 178 | 22.5% / 1.3% | 29.2% / 83.5% | 53.8% |
| DQN A: Old Baseline | `dominated_by_few_high_impact_blunders` | 262 | 13.4% / 0.3% | 61.1% / 95.3% | 48.7% |
| DQN B: Double DQN | `dominated_by_few_high_impact_blunders` | 257 | 8.9% / 0.3% | 70.0% / 95.2% | 28.9% |
| DQN C: Sup-Init + Double DQN | `dominated_by_few_high_impact_blunders` | 230 | 14.3% / 0.8% | 43.9% / 83.7% | 32.8% |
| Tabular Q A: Old v1 (first_legal) | `dominated_by_few_high_impact_blunders` | 231 | 10.4% / 0.3% | 64.9% / 95.1% | 44.9% |
| Tabular Q B: v1 + Safe Default | `dominated_by_few_high_impact_blunders` | 221 | 10.9% / 0.3% | 59.7% / 92.6% | 40.4% |
| Tabular Q C: v2 Compact+Split | `dominated_by_few_high_impact_blunders` | 183 | 11.5% / 0.5% | 53.0% / 90.1% | 42.8% |
| Random AI | `dominated_by_few_high_impact_blunders` | 368 | 7.1% / 0.2% | 74.2% / 97.0% | 35.5% |
