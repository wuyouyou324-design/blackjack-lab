# Blackjack Lab — Regret-First Evaluation Report

- **Dataset**: `ml_artifacts/datasets/formal_6d` (`dataset_v1.0`, split=`test`, n=155: exact=118, hybrid/MC=37)
- **Oracle**: `Blackjack 1.1` (`mode=auto`, `num_simulations=500`, MC action mean SE=`0.049205`, max SE=`0.109767`)
- **Leakage Verified**: `True` | **Paired Live Eval**: `0` shoes (`eval_seed=9001`)

## Primary Metrics: Single-Decision Regret (vs Blackjack 1.1 Oracle)

| Model | Family | Mode | Mean Regret | Median | p95 | 95% Boot CI | Agree (Strict / Noise) | MAE / RMSE | Illegal |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EV Maximizer AI (DP Approx) | `math_dp_approx` | `skipped_missing_exact_cards` | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| Basic Strategy AI | `rule_based` | `reconstructed_legacy_v1.0` | 0.0022 | 0.0000 | 0.0000 | [0.0001, 0.0055] | 96.13% / 96.77% | — / — | 0 |
| SupNN Old Baseline (formal_6d) | `supervised_nn` | `exact` | 0.0349 | 0.0000 | 0.2569 | [0.0159, 0.0580] | 86.45% / 89.03% | 0.1514 / 0.2271 | 0 |
| SupNN A: Baseline (strat_v1) | `supervised_nn` | `exact` | 0.0068 | 0.0000 | 0.0000 | [0.0008, 0.0161] | 95.48% / 96.13% | 0.1125 / 0.1697 | 0 |
| SupNN B: Regret-Weighted | `supervised_nn` | `exact` | 0.0099 | 0.0000 | 0.0001 | [0.0016, 0.0211] | 94.84% / 95.48% | 0.1053 / 0.1612 | 0 |
| SupNN C: EV+Regret Combined | `supervised_nn` | `exact` | 0.0067 | 0.0000 | 0.0000 | [0.0007, 0.0161] | 95.48% / 95.48% | 0.1057 / 0.1619 | 0 |
| DQN A: Old Baseline | `deep_rl` | `exact` | 0.0743 | 0.0000 | 0.3740 | [0.0449, 0.1075] | 77.42% / 78.06% | 0.3995 / 0.5842 | 0 |
| DQN B: Double DQN | `deep_rl` | `exact` | 0.0596 | 0.0000 | 0.3104 | [0.0369, 0.0840] | 74.84% / 76.77% | 0.3500 / 0.4806 | 0 |
| DQN C: Sup-Init + Double DQN | `deep_rl` | `exact` | 0.0602 | 0.0000 | 0.3246 | [0.0347, 0.0912] | 78.71% / 80.00% | 0.3684 / 0.5468 | 0 |
| Tabular Q A: Old v1 (first_legal) | `tabular_rl` | `exact,exact_except_ten_face_alias` | 0.0654 | 0.0000 | 0.3753 | [0.0394, 0.0959] | 78.06% / 79.35% | 0.4237 / 0.5400 | 0 |
| Tabular Q B: v1 + Safe Default | `tabular_rl` | `exact,exact_except_ten_face_alias` | 0.0647 | 0.0000 | 0.3753 | [0.0387, 0.0951] | 78.06% / 79.35% | 0.4237 / 0.5400 | 0 |
| Tabular Q C: v2 Compact+Split | `tabular_rl` | `exact,exact_except_ten_face_alias` | 0.0243 | 0.0000 | 0.1676 | [0.0132, 0.0372] | 83.87% / 86.45% | 0.2746 / 0.3937 | 0 |
| Random AI | `random_baseline` | `exact` | 0.4652 | 0.2995 | 1.5235 | [0.3811, 0.5502] | 30.32% / 33.55% | — / — | 0 |

## Secondary Metrics: Full-Hand Simulated Reward Validation (Paired Shoes)

| Model | Family | Episodes | Avg Reward (±SE) | 95% t-CI | Win% | Latency Mean / p95 (ms) | Illegal Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |

## Exact Oracle vs Hybrid Monte Carlo Regret

| Model | Exact n | Exact Mean Regret | Exact Agree | Hybrid/MC n | Hybrid Mean Regret | Hybrid Agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Basic Strategy AI | 118 | 0.0009 | 96.61% | 37 | 0.0062 | 94.59% |
| SupNN Old Baseline (formal_6d) | 118 | 0.0221 | 94.07% | 37 | 0.0759 | 62.16% |
| SupNN A: Baseline (strat_v1) | 118 | 0.0008 | 97.46% | 37 | 0.0259 | 89.19% |
| SupNN B: Regret-Weighted | 118 | 0.0049 | 96.61% | 37 | 0.0259 | 89.19% |
| SupNN C: EV+Regret Combined | 118 | 0.0009 | 96.61% | 37 | 0.0254 | 91.89% |
| DQN A: Old Baseline | 118 | 0.0642 | 82.20% | 37 | 0.1067 | 62.16% |
| DQN B: Double DQN | 118 | 0.0422 | 84.75% | 37 | 0.1152 | 43.24% |
| DQN C: Sup-Init + Double DQN | 118 | 0.0612 | 78.81% | 37 | 0.0570 | 78.38% |
| Tabular Q A: Old v1 (first_legal) | 118 | 0.0590 | 83.05% | 37 | 0.0860 | 62.16% |
| Tabular Q B: v1 + Safe Default | 118 | 0.0590 | 83.05% | 37 | 0.0829 | 62.16% |
| Tabular Q C: v2 Compact+Split | 118 | 0.0089 | 88.98% | 37 | 0.0735 | 67.57% |
| Random AI | 118 | 0.4855 | 30.51% | 37 | 0.4006 | 29.73% |

## Paired Difference Tests (Regret per Decision)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SupNN A: Baseline (strat_v1) − Basic Strategy AI | 155 | +0.0047 | 0.0039 | [-0.0030, +0.0123] | [-0.0001, +0.0131] | 0.2311 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − SupNN Old Baseline (formal_6d) | 155 | -0.0281 | 0.0100 | [-0.0479, -0.0083] | [-0.0500, -0.0107] | 0.005608 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − SupNN B: Regret-Weighted | 155 | -0.0031 | 0.0031 | [-0.0092, +0.0030] | [-0.0092, +0.0000] | 0.3189 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − SupNN C: EV+Regret Combined | 155 | +0.0001 | 0.0001 | [-0.0001, +0.0003] | [-0.0001, +0.0003] | 0.46 | `insufficient_evidence` |
| SupNN A: Baseline (strat_v1) − DQN A: Old Baseline | 155 | -0.0675 | 0.0162 | [-0.0996, -0.0355] | [-0.1005, -0.0396] | 5.2e-05 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − DQN B: Double DQN | 155 | -0.0528 | 0.0116 | [-0.0758, -0.0299] | [-0.0766, -0.0311] | 1.1e-05 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − DQN C: Sup-Init + Double DQN | 155 | -0.0534 | 0.0145 | [-0.0821, -0.0246] | [-0.0839, -0.0286] | 0.000334 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q A: Old v1 (first_legal) | 155 | -0.0586 | 0.0148 | [-0.0879, -0.0293] | [-0.0888, -0.0317] | 0.000119 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q B: v1 + Safe Default | 155 | -0.0579 | 0.0148 | [-0.0871, -0.0286] | [-0.0882, -0.0310] | 0.000139 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Tabular Q C: v2 Compact+Split | 155 | -0.0175 | 0.0051 | [-0.0275, -0.0075] | [-0.0277, -0.0080] | 0.000713 | `statistically_distinguishable` |
| SupNN A: Baseline (strat_v1) − Random AI | 155 | -0.4584 | 0.0432 | [-0.5437, -0.3731] | [-0.5429, -0.3746] | 0 | `statistically_distinguishable` |

## Paired Difference Tests (Reward per Episode)

| Pair (A − B) | n | Mean Diff | Paired SE | 95% t-CI | 95% Boot CI | p-value | Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |

## Error Concentration Diagnosis

| Model | Concentration Type | Disagreements | Low (<0.02) % of Errors / Regret | High (>=0.10) % of Errors / Regret | Top 10% Error Share |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Basic Strategy AI | `dominated_by_few_high_impact_blunders` | 6 | 50.0% / 6.8% | 16.7% / 63.7% | 63.7% |
| SupNN Old Baseline (formal_6d) | `dominated_by_few_high_impact_blunders` | 21 | 14.3% / 0.7% | 61.9% / 93.3% | 44.4% |
| SupNN A: Baseline (strat_v1) | `dominated_by_few_high_impact_blunders` | 7 | 28.6% / 1.8% | 42.9% / 88.9% | 55.3% |
| SupNN B: Regret-Weighted | `dominated_by_few_high_impact_blunders` | 8 | 25.0% / 1.2% | 50.0% / 92.4% | 38.1% |
| SupNN C: EV+Regret Combined | `dominated_by_few_high_impact_blunders` | 7 | 28.6% / 0.5% | 42.9% / 90.1% | 56.0% |
| DQN A: Old Baseline | `dominated_by_few_high_impact_blunders` | 35 | 5.7% / 0.1% | 80.0% / 97.1% | 38.5% |
| DQN B: Double DQN | `dominated_by_few_high_impact_blunders` | 39 | 7.7% / 0.4% | 74.4% / 95.1% | 34.4% |
| DQN C: Sup-Init + Double DQN | `dominated_by_few_high_impact_blunders` | 33 | 9.1% / 0.2% | 72.7% / 95.7% | 37.4% |
| Tabular Q A: Old v1 (first_legal) | `dominated_by_few_high_impact_blunders` | 34 | 2.9% / 0.0% | 79.4% / 95.8% | 36.1% |
| Tabular Q B: v1 + Safe Default | `dominated_by_few_high_impact_blunders` | 34 | 2.9% / 0.0% | 76.5% / 94.8% | 36.5% |
| Tabular Q C: v2 Compact+Split | `dominated_by_few_high_impact_blunders` | 25 | 8.0% / 0.1% | 52.0% / 83.3% | 35.5% |
| Random AI | `dominated_by_few_high_impact_blunders` | 108 | 0.9% / 0.0% | 93.5% / 99.4% | 27.7% |
